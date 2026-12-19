"""
End-to-End Inference Pipeline for VLA Web Agent — Candidate-Based.

Reads real webpage → understands instruction → presents candidates →
generates action with candidate index → executes → repeats until done.

Features:
  - Full step loop with environment interaction
  - Candidate-based element selection
  - Uncertainty-based replanning
  - Max steps + failure detection
  - Action validation against candidate list
  - Detailed logging
  - C1 FIX: Shuffle candidates after scoring to match training distribution
  - S6 FIX: _scroll_attempts initialized and reset properly
  - M2 FIX: Action masking accounts for contenteditable, role='textbox'
  - I1: DOM context passed in prompt
  - I2: Semantic candidate ranking (optional)
  - I4: Bounding boxes restored in candidates
  - I5: Planning layer integration
"""
from __future__ import annotations

import asyncio
import json
import logging
import hashlib
import math
import random
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional

from models.action_decoder import ActionDecoder
from models.prompt_builder import PromptBuilder
from models.uncertainty import TokenUncertainty
from environment.playwright_env import BrowserEnvironment, BrowserState, WebAction
from inference.action_checks import Check, postcheck, precheck
from memory.failure_detector import FailureDetector, FailureType
from utils.config import VLAConfig, load_config
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)

# ── Interactable element filters ─────────────────────────────

INTERACTABLE_TAGS = {
    "button", "input", "textarea", "select", "a",
    "option", "label", "summary",
}
INTERACTABLE_ROLES = {
    "button", "link", "menuitem", "tab", "checkbox", "radio",
    "switch", "option", "combobox", "searchbox", "textbox",
    "listbox", "slider", "spinbutton", "treeitem",
}

# Common stop words to ignore when matching task to candidates
_STOP_WORDS = {
    "the", "a", "an", "in", "on", "to", "of", "and", "or", "for",
    "is", "it", "at", "by", "from", "into", "then", "click",
    "type", "select", "scroll", "search", "find", "go", "open",
    "press", "enter", "submit", "field", "button", "page",
}


class VLAAgent:
    """
    End-to-end VLA Web Agent for autonomous web navigation.

    Uses candidate-based element selection: DOM elements are presented
    as numbered candidates, and the model picks a candidate index.

    Parameters
    ----------
    config : VLAConfig, optional
    device : str
    use_mock : bool
        If True, use mock browser environment.
    """

    def __init__(
        self,
        config: Optional[VLAConfig] = None,
        device: str = "cuda",
        use_mock: bool = False,
        backend: str = "local",
    ):
        self.config = config or load_config()
        self.device = device
        self.use_mock = use_mock
        self.backend = backend.lower()   # "local" or "groq"
        self.output_dir = None   # Set externally for screenshot saving

        self.model = None
        self.prompt_builder = PromptBuilder(
            max_candidates=getattr(self.config.data, 'max_candidates', 64),
        )
        self.action_decoder = ActionDecoder()
        self.uncertainty = TokenUncertainty(
            min_log_prob=self.config.uncertainty.min_log_prob_threshold,
            beam_width=self.config.uncertainty.beam_width,
            max_regenerations=self.config.uncertainty.max_regenerations,
        )

        self.env = BrowserEnvironment(
            max_steps=self.config.environment.max_steps,
            timeout=self.config.environment.timeout_ms,
            headless=self.config.environment.headless,
            viewport_width=self.config.environment.viewport_width,
            viewport_height=self.config.environment.viewport_height,
            use_mock=use_mock,
            episode_timeout_s=getattr(self.config.environment, "episode_timeout_s", 600.0),
        )
        self.failure_detector = FailureDetector(
            loop_window=4,
            stale_threshold=3,
            max_steps=self.config.environment.max_steps,
        )

        # S6 FIX: Initialize _scroll_attempts in __init__
        self._scroll_attempts = 0
        # (node_id, action, value) of the last action that passed its checks
        self._last_done = None
        # (page URL, element text) of elements that failed their checks this task
        self._failed = set()

        # I2: Optional semantic candidate ranker
        self._candidate_ranker = None

        # I5: Optional planning layer
        self._task_planner = None
        self._subgoals: List[str] = []

    def load_model(self, checkpoint: Optional[str] = None) -> None:
        """Load the VLA model (local Qwen3-VL) or initialise Groq backend."""
        if self.backend == "groq":
            from models.groq_model import GroqModel
            self.model = GroqModel(config=self.config)
            self.model.load()
            if checkpoint:
                logger.warning(
                    "--checkpoint is ignored when --backend groq is used "
                    "(Groq runs cloud weights)."
                )
        else:
            from models.vla_model import VLAModel
            self.model = VLAModel(config=self.config, device=self.device)
            self.model.load()
            if checkpoint:
                self.model.load_lora(checkpoint)
                logger.info(f"Loaded checkpoint: {checkpoint}")

    async def run_task(
        self,
        url: str,
        task: str,
        max_steps: Optional[int] = None,
        goal_check: Optional[Callable[[Any], Awaitable[bool]]] = None,
    ) -> Dict[str, Any]:
        """
        Execute a full web task autonomously.

        Parameters
        ----------
        url : str
            Starting URL.
        task : str
            Natural language task instruction.
        max_steps : int, optional
            Override max steps.
        goal_check : async callable(env) -> bool, optional
            For benchmarks: checked before every step. When it returns True the
            task ends as a success, and the result gets "goal_reached".

        Returns
        -------
        dict with:
          - "success": bool
          - "steps": list of step results
          - "total_steps": int
          - "total_time_ms": float
          - "final_url": str
          - "error": str (if any)
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        max_steps = max_steps or self.config.environment.max_steps
        start_time = time.time()
        step_results = []

        # S6 FIX: Reset scroll attempts at task start
        self._scroll_attempts = 0
        self._last_done = None
        self._failed = set()

        # Start browser and navigate
        await self.env.start()
        try:
            result = await self._run_loop(url, task, max_steps, start_time,
                                          step_results, goal_check)
            if goal_check is not None:
                result["goal_reached"] = bool(result.get("goal_reached")) or await goal_check(self.env)
            return result
        finally:
            await self.env.close()

    async def _run_loop(self, url, task, max_steps, start_time, step_results, goal_check):
        """The step loop of run_task; the browser is already started."""
        previous_action_str = ""
        duplicate_count = 0
        blocked_in_a_row = 0
        state = await self.env.reset(url)
        self.failure_detector.reset()
        prev_state_dict: dict | None = None

        # I5: Generate planning subgoals
        if self._task_planner:
            self._subgoals = self._task_planner.plan(task, url)

        # Save initial screenshot
        if state.screenshot and self.output_dir:
            path = self.output_dir / "step_00_initial.png"
            state.screenshot.save(str(path))
            print(f"  📸 Saved: {path}")

        logger.info(f"Task: {task}")
        logger.info(f"URL: {url}")
        logger.info(f"Page: {state.page_title}")

        for step in range(max_steps):
            logger.info(f"\n--- Step {step + 1}/{max_steps} ---")

            if goal_check is not None and await goal_check(self.env):
                result = self._make_result(success=True, steps=step_results,
                                           start_time=start_time, url=state.url)
                result["goal_reached"] = True
                return result

            # ── CAPTCHA detection ────────────────────────────
            # Detect Google bot-check / reCAPTCHA pages and pause
            # so the human can solve manually (requires headless=false).
            captcha_paused = await self._handle_captcha_if_needed(state)
            if captcha_paused:
                # Re-extract state after human solved CAPTCHA
                state = await self.env.extract_state()
                logger.info("Resuming after CAPTCHA solved")

            # Check error/done conditions
            if state.error:
                logger.warning(f"Error detected: {state.error}")
                return self._make_result(
                    success=False,
                    steps=step_results,
                    start_time=start_time,
                    url=state.url,
                    error=state.error,
                )

            if state.done:
                logger.info("Task marked as done by environment")
                return self._make_result(
                    success=True,
                    steps=step_results,
                    start_time=start_time,
                    url=state.url,
                )

            # Build candidate list from current DOM elements
            candidates = self._build_candidates_from_state(state, task=task)
            if self.config.checks.enabled and self._failed:
                # Elements that failed their checks on this page stay out.
                kept = [dict(c) for c in candidates
                        if (state.url, str(c.get("text", "")).strip().lower()) not in self._failed]
                if kept:
                    for i, c in enumerate(kept):
                        c["candidate_index"] = i
                    candidates = kept

            # I5: Get current subgoal context
            subgoal_context = ""
            if self._subgoals:
                from models.task_planner import TaskPlanner
                planner = TaskPlanner(self.model, self.prompt_builder)
                subgoal = planner.get_current_subgoal(
                    self._subgoals, step, max_steps
                )
                if subgoal and subgoal != task:
                    subgoal_context = f"Current subgoal: {subgoal}"

            # Generate action (use raw screenshot — matches training)
            action_result = await self._generate_action(
                state, task, candidates,
                subgoal_context=subgoal_context,
            )
            step_results.append(action_result)

            action = action_result.get("action")

            # ── Auto-scroll fallback ─────────────────────────
            # If model fails to generate valid action, try scrolling
            # to reveal more elements, then re-prompt
            if action is None:
                auto_scrolled = await self._auto_scroll_fallback(state)
                if auto_scrolled:
                    state = await self.env.extract_state()
                    logger.info("  Auto-scrolled (invalid action fallback)")
                else:
                    logger.warning("Failed to generate valid action")
                continue

            # Check STOP/DONE
            if action.get("action") in ("STOP", "DONE"):
                logger.info("Model predicted STOP — task complete")
                return self._make_result(
                    success=True,
                    steps=step_results,
                    start_time=start_time,
                    url=state.url,
                )

            # ── Duplicate action detection ───────────────────
            action_str = json.dumps(action, sort_keys=True)
            if action_str == previous_action_str:
                duplicate_count += 1
                if duplicate_count >= 2:
                    meaningful = any(
                        (s.get("action") or {}).get("action")
                        in ("CLICK", "TYPE", "SELECT")
                        for s in step_results
                    )
                    label = "✅" if meaningful else "⚠️"
                    logger.info(
                        f"Same action repeated {duplicate_count+1} times — "
                        f"auto-completing task (meaningful={meaningful})"
                    )
                    print(
                        f"  {label} Auto-DONE: same action repeated "
                        f"{duplicate_count+1} times"
                    )
                    return self._make_result(
                        success=meaningful,
                        steps=step_results,
                        start_time=start_time,
                        url=state.url,
                    )
            else:
                duplicate_count = 0
            previous_action_str = action_str

            # ── Handle SCROLL action ─────────────────────────
            if action.get("action") == "SCROLL":
                direction = action.get("direction", "down")
                amount = int(action.get("amount", 400))
                scroll_action = WebAction(
                    action="SCROLL",
                    direction=direction,
                    amount=amount,
                )
                logger.info(f"Executing: SCROLL {direction} {amount}px")
                new_state = await self.env.step(scroll_action)
                state = new_state
                continue

            # Map candidate index → node_id and execute. With checks on,
            # the action is checked before and after, and a failed one is
            # repaired or re-grounded on another element.
            if self.config.checks.enabled:
                new_state, check_log, action = await self._execute_checked(
                    state, task, candidates, action,
                )
                action_result["checks"] = check_log
                action_result["executed"] = action
            else:
                web_action = self._candidate_to_web_action(action, candidates)
                new_state = None
                if web_action is not None:
                    logger.info(f"Executing: {web_action.to_history_string()}")
                    new_state = await self.env.step(web_action)
            if new_state is None and action_result.get("checks"):
                # Every element the model was sure of failed its checks. They
                # stay out of later steps; two blocked steps in a row end the
                # task with the reason.
                blocked_in_a_row += 1
                action_result["blocked"] = self._describe_checks(action_result["checks"])
                if blocked_in_a_row >= 2:
                    return self._make_result(
                        success=False,
                        steps=step_results,
                        start_time=start_time,
                        url=state.url,
                        error="Blocked: " + action_result["blocked"],
                    )
                state = await self.env.extract_state()
                continue
            blocked_in_a_row = 0
            if new_state is None:
                auto_scrolled = await self._auto_scroll_fallback(state)
                if auto_scrolled:
                    state = await self.env.extract_state()
                    logger.info("  Auto-scrolled (no element could take the action)")
                else:
                    logger.warning("No candidate element could take the action")
                continue

            logger.info(
                f"  → Page: {new_state.page_title} URL: {new_state.url}"
            )

            # The environment refused or failed the action (episode
            # timeout, max steps, element not found): surface it
            # instead of carrying on as if the action had happened.
            if new_state.error:
                logger.warning(f"Action not executed: {new_state.error}")
                if new_state.done:
                    return self._make_result(
                        success=False,
                        steps=step_results,
                        start_time=start_time,
                        url=new_state.url,
                        error=new_state.error,
                    )

            # Save step screenshot
            if new_state.screenshot and self.output_dir:
                action_type = action.get('action', 'UNK')
                candidate = action.get('candidate', '?')
                fname = f"step_{step+1:02d}_{action_type}_c{candidate}.png"
                path = self.output_dir / fname
                new_state.screenshot.save(str(path))
                print(f"  📸 Saved: {path}")

            # Failure detection
            curr_state_dict = {
                "url": new_state.url,
                "page_title": new_state.page_title,
                "html_snippet": (
                    new_state.dom_tree[:500] if new_state.dom_tree else ""
                ),
                "dom_hash": hashlib.md5(
                    (new_state.dom_tree or "").encode("utf-8", "ignore")
                ).hexdigest(),
            }
            failure = self.failure_detector.detect(
                prev_state=prev_state_dict,
                curr_state=curr_state_dict,
                action=action,
            )
            if failure != FailureType.NONE:
                logger.warning(
                    f"Failure detected: {failure.value} — stopping"
                )
                return self._make_result(
                    success=False,
                    steps=step_results,
                    start_time=start_time,
                    url=new_state.url,
                    error=f"Failure: {failure.value}",
                )

            prev_state_dict = curr_state_dict
            state = new_state

        # Max steps reached
        return self._make_result(
            success=False,
            steps=step_results,
            start_time=start_time,
            url=state.url,
            error="Max steps reached",
        )

    def _build_candidates_from_state(
        self,
        state: BrowserState,
        task: str = "",
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Build a filtered, scored candidate list from browser state.

        Pipeline:
        1. Filter to interactable + visible elements only
        2. Score by task-text similarity (word overlap or I2 semantic)
        3. Sort by score (best matches first)
        4. Keep top N candidates
        5. I4: Include bounding box data
        6. C1 FIX: Shuffle after scoring to match training distribution
        """
        elements = state.dom_elements or []
        max_candidates = getattr(self.config.data, 'max_candidates', 64)

        # ── Step 1: Filter to interactable only ──────────────
        interactable = []
        for el in elements:
            if not el.get("is_visible", True):
                continue

            tag = el.get("tag", "").lower()
            role = el.get("attributes", {}).get("role", "").lower()

            is_ok = (
                tag in INTERACTABLE_TAGS
                or role in INTERACTABLE_ROLES
                or el.get("is_interactable", False)
            )
            if is_ok:
                interactable.append(el)

        # ── Step 2: Score by task similarity ──────────────────
        task_words = {
            w.lower()
            for w in task.split()
            if len(w) > 2 and w.lower() not in _STOP_WORDS
        }

        scored = []
        for el in interactable:
            # Build searchable text from element
            parts = [el.get("text", "")]
            attrs = el.get("attributes", {})
            for key in ("placeholder", "aria-label", "title", "name", "value", "alt"):
                if key in attrs:
                    parts.append(attrs[key])
            el_text = " ".join(parts).lower()

            # Word overlap score
            score = sum(1 for w in task_words if w in el_text)

            # Boost input/textarea for TYPE tasks
            tag = el.get("tag", "").lower()
            if tag in ("input", "textarea") and any(
                w in task.lower() for w in ("type", "enter", "write", "input", "fill")
            ):
                score += 3

            scored.append((score, el))

        # ── Step 3: Sort and limit ────────────────────────────
        scored.sort(key=lambda x: x[0], reverse=True)
        selected = scored[:max_candidates]

        # ── Step 4: Build candidate dicts ────────────────────
        candidates = []
        for i, (score, el) in enumerate(selected):
            attrs = el.get("attributes", {})
            text = (
                el.get("text", "")
                or attrs.get("placeholder", "")
                or attrs.get("aria-label", "")
                or attrs.get("title", "")
                or attrs.get("name", "")
                or attrs.get("value", "")
            )
            text = str(text)[:200]

            # I4: Restore bounding box for spatial grounding
            bbox = el.get("bbox")

            candidates.append({
                "candidate_index": i,
                "tag": el.get("tag", "div"),
                "text": text,
                "attributes": attrs,
                "node_id": el.get("node_id", -1),
                "backend_node_id": el.get("node_id", -1),  # C4: for evaluation
                "bbox": bbox,       # I4: restored
                "score": score,
            })

        if not candidates and interactable:
            # Fallback: keep first N interactable without scoring
            for i, el in enumerate(interactable[:max_candidates]):
                attrs = el.get("attributes", {})
                text = (
                    el.get("text", "")
                    or attrs.get("placeholder", "")
                    or attrs.get("aria-label", "")
                    or attrs.get("title", "")
                    or attrs.get("name", "")
                    or attrs.get("value", "")
                )
                text = str(text)[:200]

                bbox = el.get("bbox")

                candidates.append({
                    "candidate_index": i,
                    "tag": el.get("tag", "div"),
                    "text": text,
                    "attributes": attrs,
                    "node_id": el.get("node_id", -1),
                    "backend_node_id": el.get("node_id", -1),
                    "bbox": bbox,
                    "score": 0,
                })

        # ── C1 FIX: Shuffle after scoring to match training distribution ──
        # During training, candidates are shuffled randomly. Without shuffling
        # at inference, the model always sees highest-scoring candidates first,
        # creating a distribution mismatch. We shuffle AFTER limiting to top-N
        # so the model sees the same kind of random ordering it learned from.
        random.shuffle(candidates)

        # Re-index after shuffle
        for i, c in enumerate(candidates):
            c["candidate_index"] = i

        # Debug: print candidate summary for verification
        if not verbose:
            return candidates
        print("\n===== CANDIDATES =====")
        for c in candidates:
            attrs = c.get("attributes", {})
            print(
                f"[{c['candidate_index']}] "
                f"{c['tag']} "
                f"text='{c['text']}' "
                f"placeholder='{attrs.get('placeholder', '')}' "
                f"name='{attrs.get('name', '')}' "
                f"aria='{attrs.get('aria-label', '')}'"
            )
        print("======================\n")

        return candidates

    # ── Visual highlighting ──────────────────────────────────

    def _highlight_candidates(
        self,
        screenshot: Image.Image,
        candidates: List[Dict[str, Any]],
        viewport_info: Dict[str, Any],
    ) -> Image.Image:
        """
        Draw bounding boxes and index labels on the screenshot
        for each candidate element. Returns a new annotated image.
        """
        img = screenshot.copy()
        draw = ImageDraw.Draw(img)

        sx = viewport_info.get("scrollX", 0)
        sy = viewport_info.get("scrollY", 0)

        # Color palette for different element types
        tag_colors = {
            "input": "#FF4444",
            "textarea": "#FF4444",
            "button": "#4444FF",
            "a": "#44AA44",
            "select": "#FF8800",
        }

        for c in candidates:
            bbox = c.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            x, y, w, h = bbox

            # Adjust for scroll offset (bbox is page-relative)
            x1 = x - sx
            y1 = y - sy
            x2 = x1 + w
            y2 = y1 + h

            # Skip elements outside viewport
            if x2 < 0 or y2 < 0 or x1 > img.width or y1 > img.height:
                continue

            tag = c.get("tag", "").lower()
            color = tag_colors.get(tag, "#FF0000")

            # Draw rectangle
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

            # Draw index label
            idx = c.get("candidate_index", "?")
            label = str(idx)
            label_y = max(0, y1 - 14)
            draw.rectangle([x1, label_y, x1 + 18, label_y + 14], fill=color)
            draw.text((x1 + 2, label_y), label, fill="white")

        return img

    # ── Action masking ───────────────────────────────────────

    @staticmethod
    def _mask_action(
        action: Dict[str, Any],
        candidates: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Mask impossible actions based on available candidates.

        M2 FIX: Expanded to account for contenteditable divs and
        role='textbox' in addition to <input> and <textarea> tags.
        """
        action_type = action.get("action", "")

        # M2 FIX: Expanded type-able element detection
        typeable_tags = {"input", "textarea"}
        typeable_roles = {"textbox", "searchbox", "combobox"}
        has_typeable = any(
            c.get("tag", "").lower() in typeable_tags
            or c.get("attributes", {}).get("role", "").lower() in typeable_roles
            or c.get("attributes", {}).get("contenteditable", "").lower() in ("true", "")
            for c in candidates
        )
        has_selects = any(c.get("tag", "").lower() == "select" for c in candidates)

        if action_type == "TYPE" and not has_typeable:
            logger.info("  Action mask: TYPE → CLICK (no typeable fields)")
            action["action"] = "CLICK"
            action.pop("value", None)

        if action_type == "SELECT" and not has_selects:
            logger.info("  Action mask: SELECT → CLICK (no select fields)")
            action["action"] = "CLICK"
            action.pop("value", None)

        # Clamp candidate index
        if "candidate" in action and candidates:
            idx = action["candidate"]
            if isinstance(idx, int) and idx >= len(candidates):
                action["candidate"] = len(candidates) - 1
                logger.info(f"  Action mask: clamped candidate {idx} → {action['candidate']}")

        return action

    def _candidate_to_web_action(
        self,
        action: Dict[str, Any],
        candidates: List[Dict[str, Any]],
    ) -> Optional[WebAction]:
        """
        Map a candidate-based action to a WebAction with the real node_id.
        """
        candidate_idx = action.get("candidate", -1)

        if candidate_idx < 0 or candidate_idx >= len(candidates):
            return None

        node_id = candidates[candidate_idx].get("node_id", -1)
        if node_id < 0:
            return None

        return WebAction(
            action=action.get("action", "CLICK").upper(),
            element_id=node_id,
            value=action.get("value", ""),
            direction=action.get("direction", "down"),
            amount=int(action.get("amount", 300)),
        )

    async def _auto_scroll_fallback(self, state: BrowserState) -> bool:
        """
        Auto-scroll the page as a fallback when the model can't find
        a valid candidate.

        S6 FIX: _scroll_attempts is now properly initialized in __init__
        and reset at the start of run_task().
        """
        max_scroll_attempts = getattr(
            self.config.environment, "max_scroll_attempts", 3
        )

        if self._scroll_attempts >= max_scroll_attempts:
            logger.info(
                f"  Max scroll attempts ({max_scroll_attempts}) reached"
            )
            self._scroll_attempts = 0  # Reset for next step
            return False

        self._scroll_attempts += 1
        scroll_action = WebAction(
            action="SCROLL", direction="down", amount=400
        )
        try:
            await self.env.step(scroll_action)
            logger.info(
                f"  Auto-scroll attempt {self._scroll_attempts}/"
                f"{max_scroll_attempts}"
            )
            return True
        except Exception as e:
            logger.warning(f"  Auto-scroll failed: {e}")
            return False

    async def _generate_action(
        self,
        state: BrowserState,
        task: str,
        candidates: List[Dict[str, Any]],
        screenshot_override: Optional[Image.Image] = None,
        subgoal_context: str = "",
        verbose: bool = True,
        allow_revote: bool = True,
    ) -> Dict[str, Any]:
        """
        Generate and validate an action for the current state.

        Uses uncertainty estimation and regeneration if needed. With checks
        on, a valid answer below checks.revote_below confidence is re-asked
        with shuffled candidates and decided by vote.
        """
        # Use annotated screenshot if provided
        screenshot_to_use = screenshot_override or state.screenshot

        # I1: Build DOM context from interactable nodes only
        dom_context = ""
        if state.serialized_dom:
            dom_context = state.serialized_dom

        # Build prompt with candidate list
        extra_context = f"URL: {state.url}\nPage: {state.page_title}"
        if subgoal_context:
            extra_context += f"\n{subgoal_context}"

        messages = self.prompt_builder.build_chat_messages(
            task=task,
            candidates=candidates,
            action_history=state.action_history,
            screenshot_placeholder=screenshot_to_use is not None,
            extra_context=extra_context,
            dom_context=dom_context,      # I1
        )

        # Debug: print full prompt for verification
        num_cands = len(candidates)
        img_size = screenshot_to_use.size if screenshot_to_use else None
        if verbose:
            print(f"  [DEBUG] Candidates: {num_cands}, Screenshot: {img_size}")
            print(f"  [DEBUG] Sampling: temperature=0.2, top_p=0.9, max_new_tokens=64")

            # Print the text prompt the model will see
            text_prompt = self.prompt_builder.build_text_prompt(
                task=task,
                candidates=candidates,
                action_history=state.action_history,
                extra_context=extra_context,
                dom_context=dom_context,
            )
            print(f"\n===== FULL PROMPT =====")
            print(text_prompt)
            print(f"=======================\n")

        # Generate with log probabilities
        start = time.time()
        result = self.model.generate(
            messages=messages,
            image=screenshot_to_use,
            temperature=0.2,
            top_p=0.9,
            max_new_tokens=64,
            return_log_probs=True,
        )
        latency_ms = (time.time() - start) * 1000

        logger.info(f"  Generated: {result['text'][:200]}")
        if verbose:
            print(f"  [DEBUG] Raw model output: {result['text'][:300]}")
        logger.info(f"  Avg log prob: {result.get('avg_log_prob', 0):.3f}")

        # Parse and validate
        action, is_valid, error = self.action_decoder.parse_and_validate(
            result["text"], num_candidates=num_cands,
        )

        # Check uncertainty — regenerate if low confidence
        uncertainty = self.uncertainty.assess(result)
        if uncertainty.should_regenerate and not is_valid:
            logger.info(
                f"  Low confidence ({uncertainty.reason}) — regenerating..."
            )
            for attempt in range(self.uncertainty.max_regenerations):
                result = self.model.generate(
                    messages=messages,
                    image=screenshot_to_use,
                    temperature=0.3 + attempt * 0.1,
                    return_log_probs=True,
                )
                action, is_valid, error = (
                    self.action_decoder.parse_and_validate(
                        result["text"], num_candidates=num_cands,
                    )
                )
                if is_valid:
                    logger.info(
                        f"  Regeneration {attempt + 1} succeeded"
                    )
                    break

        # Apply action masking (prevent impossible actions)
        if is_valid and action is not None:
            action = self._mask_action(action, candidates)

        if not is_valid:
            logger.warning(f"  Invalid action: {error}")
            print(f"  Invalid action: {error}")
            print(f"  Raw output was: {result['text'][:200]}")

        confidence = math.exp(result.get("avg_log_prob", 0) or 0)
        revoted = False
        cfg = self.config.checks
        if (allow_revote and is_valid and action is not None
                and confidence < cfg.revote_below and cfg.revote_passes > 0
                and str(action.get("action", "")).upper() in ("CLICK", "TYPE", "SELECT")
                and isinstance(action.get("candidate"), int)
                and 0 <= action["candidate"] < num_cands):
            logger.info(f"  Confidence {confidence:.2f} < {cfg.revote_below}: re-asking")
            action = await self._revote(state, task, candidates, action, confidence,
                                        subgoal_context=subgoal_context)
            revoted = True

        return {
            "action": action if is_valid else None,
            "raw_output": result["text"],
            "avg_log_prob": result.get("avg_log_prob", 0),
            "confidence": confidence,
            "revoted": revoted,
            "latency_ms": latency_ms,
            "is_valid": is_valid,
            "error": error if not is_valid else "",
        }

    async def _execute_checked(
        self,
        state: BrowserState,
        task: str,
        candidates: List[Dict[str, Any]],
        action: Dict[str, Any],
    ):
        """Execute one action with checks before and after it.

        Before: the element must still be the one the model picked and be able
        to take the action (see inference/action_checks.precheck).
        After: the page must respond (postcheck). A click or typing that had no
        effect is redone once with real mouse and keyboard events. A covered
        element gets one Escape press to close the overlay and is then tried
        anyway; a disabled one gets one second to become enabled.

        If the element still fails, it is dropped (for the rest of the task, on
        this page) and the model is asked again over the remaining candidates,
        up to checks.max_retries times, but its new answer is used only if it
        is confident (checks.reground_min_conf); otherwise the step stops
        rather than clicking something unrelated.
        Repeating the last successful action with no effect counts as already
        done, not as a failure.

        Returns (new state or None if nothing worked, check log, executed action).
        """
        cfg = self.config.checks
        log: List[Dict[str, Any]] = []
        excluded: set = set()
        for attempt in range(cfg.max_retries + 1):
            web_action = self._candidate_to_web_action(action, candidates)
            if web_action is None:
                log.append({"attempt": attempt, "pre": {"ok": False, "reason": "bad-candidate"}})
                return None, log, action
            cand = candidates[action["candidate"]]
            entry: Dict[str, Any] = {
                "attempt": attempt, "action": web_action.action,
                "node_id": web_action.element_id, "element": str(cand.get("text", ""))[:60],
            }
            info = await self.env.inspect_element(web_action.element_id)
            pre = precheck(action, cand, info)
            if pre.reason == "disabled":
                # Pages often enable buttons a moment after loading.
                await asyncio.sleep(1.0)
                pre = precheck(action, cand, await self.env.inspect_element(web_action.element_id))
                entry["waited"] = True
            if pre.reason == "covered":
                await self.env.dismiss_overlay()
                retry = precheck(action, cand, await self.env.inspect_element(web_action.element_id))
                entry["escape"] = retry.to_dict()
                if retry.ok:
                    pre = retry
                elif retry.reason == "covered":
                    # The action goes through the DOM, so it can still reach a
                    # covered element: try it and let the after-check decide.
                    pre = Check(True, "covered", pre.detail)
            entry["pre"] = pre.to_dict()
            done_key = (web_action.element_id, web_action.action, web_action.value.strip().lower())
            if pre.ok:
                logger.info(f"Executing: {web_action.to_history_string()}")
                before = await self.env.page_signature(web_action.element_id)
                new_state = await self.env.step(web_action)
                if new_state.error:
                    entry["post"] = {"ok": False, "reason": "action-error", "detail": new_state.error}
                    log.append(entry)
                    return new_state, log, action      # the loop handles env errors
                after = await self.env.page_signature(web_action.element_id, settle_ms=cfg.settle_ms)
                post = postcheck(action, before, after)
                entry["post"] = post.to_dict()
                if not post.ok and post.reason in ("no-effect", "value-not-set", "option-not-selected"):
                    if await self.env.redo_trusted(web_action):
                        after = await self.env.page_signature(web_action.element_id, settle_ms=cfg.settle_ms)
                        post = postcheck(action, before, after)
                    entry["repair"] = post.to_dict()
                if post.ok:
                    log.append(entry)
                    self._last_done = done_key
                    if "repair" in entry:
                        new_state = await self.env.extract_state()
                    return new_state, log, action
                if post.reason == "no-effect" and done_key == self._last_done:
                    # The same click just worked; doing it again changes nothing.
                    entry["repeat"] = True
                    log.append(entry)
                    return await self.env.extract_state(), log, action
                if post.reason == "error-page":
                    await self.env.go_back()
            log.append(entry)
            if pre.reason not in ("missing", "changed"):
                self._failed.add((state.url, str(cand.get("text", "")).strip().lower()))
            logger.info(f"  Check failed ({entry.get('post', entry['pre'])['reason']}) on "
                        f"{web_action.action} node {web_action.element_id}")
            if attempt == cfg.max_retries:
                break

            state = await self.env.extract_state()
            if pre.reason in ("missing", "changed"):
                # The page changed under us: node ids are stale, start from a fresh list.
                excluded.clear()
                candidates = self._build_candidates_from_state(state, task=task, verbose=False)
            else:
                excluded.add(web_action.element_id)
                candidates = [dict(c) for c in candidates if c.get("node_id") not in excluded]
                for i, c in enumerate(candidates):
                    c["candidate_index"] = i
            if not candidates:
                break
            res = await self._generate_action(state, task, candidates,
                                              verbose=False, allow_revote=False)
            action = res.get("action")
            if not action or str(action.get("action", "")).upper() not in ("CLICK", "TYPE", "SELECT"):
                break
            if res.get("confidence", 0) < cfg.reground_min_conf:
                log.append({"attempt": attempt + 1, "stop": "unsure of another element",
                            "confidence": round(res.get("confidence", 0), 3)})
                break
        return None, log, action

    @staticmethod
    def _describe_checks(log: List[Dict[str, Any]]) -> str:
        """One line per failed attempt, e.g. "'Checkout': covered (covered by div#banner)"."""
        parts = []
        for e in log:
            if "stop" in e:
                parts.append(f"{e['stop']} (confidence {e.get('confidence')})")
                continue
            r = e.get("repair") or e.get("post") or e.get("pre") or {}
            if r and not r.get("ok", True):
                parts.append(f"'{e.get('element', '')}': {r.get('reason')}"
                             + (f" ({r['detail']})" if r.get("detail") else ""))
        return "; ".join(parts) or "no element could take the action"

    async def _revote(
        self,
        state: BrowserState,
        task: str,
        candidates: List[Dict[str, Any]],
        first: Dict[str, Any],
        first_conf: float,
        subgoal_context: str = "",
    ) -> Dict[str, Any]:
        """Ask again with the candidates in other orders and take the majority answer.

        Used only when the first answer's confidence is low (Table 3: voting on
        the least confident half of steps adds 2 to 3 points of step success).
        Ties go to the higher total confidence, then to the earlier answer.
        """
        def key(a, cands):
            node = cands[a["candidate"]]["node_id"]
            return (node, str(a.get("action", "")).upper(), str(a.get("value", "")).strip().lower())

        answers = [(key(first, candidates), first_conf, first)]
        rng = random.Random(json.dumps([c.get("node_id") for c in candidates]) + task)
        for _ in range(self.config.checks.revote_passes):
            shuffled = [dict(c) for c in candidates]
            rng.shuffle(shuffled)
            for i, c in enumerate(shuffled):
                c["candidate_index"] = i
            res = await self._generate_action(
                state, task, shuffled, subgoal_context=subgoal_context,
                verbose=False, allow_revote=False,
            )
            a = res.get("action")
            if a and isinstance(a.get("candidate"), int) and 0 <= a["candidate"] < len(shuffled):
                answers.append((key(a, shuffled), math.exp(res.get("avg_log_prob", 0) or 0), a))

        tally: Dict[Any, List[float]] = {}
        for i, (k, conf, _) in enumerate(answers):
            t = tally.setdefault(k, [0, 0.0, i])
            t[0] += 1
            t[1] += conf
        best = max(tally, key=lambda k: (tally[k][0], tally[k][1], -tally[k][2]))
        winner = dict(next(a for k, _, a in answers if k == best))
        winner["candidate"] = next(i for i, c in enumerate(candidates) if c["node_id"] == best[0])
        logger.info(f"  Re-vote over {len(answers)} answers: {tally[best][0]} picked node {best[0]}")
        return winner

    def _make_result(
        self,
        success: bool,
        steps: list,
        start_time: float,
        url: str,
        error: str = "",
    ) -> Dict[str, Any]:
        """Build the final result dict."""
        total_time = (time.time() - start_time) * 1000
        return {
            "success": success,
            "steps": steps,
            "total_steps": len(steps),
            "total_time_ms": total_time,
            "final_url": url,
            "error": error,
        }

    # ── CAPTCHA handling ─────────────────────────────────────────

    # Known CAPTCHA / bot-check URL patterns
    _CAPTCHA_URL_PATTERNS = (
        "google.com/sorry",           # Google bot-check
        "recaptcha",                  # reCAPTCHA embed
        "challenges.cloudflare.com",  # Cloudflare turnstile
        "captcha",                    # generic
        "robot",                      # generic
        "bot-check",                  # generic
        "are-you-a-human",            # generic
    )
    _CAPTCHA_TITLE_PATTERNS = (
        "unusual traffic",
        "not a robot",
        "captcha",
        "verify you",
        "security check",
        "blocked",
        "just a moment",             # Cloudflare
    )

    async def _handle_captcha_if_needed(
        self,
        state: BrowserState,
    ) -> bool:
        """
        Detect CAPTCHA / bot-check pages and pause for human intervention.

        Detection: checks current URL and page title against known patterns.

        If detected (and headless=False so the browser is visible):
          - Prints a clear notice with the URL
          - Blocks on input() so the human can solve the CAPTCHA manually
          - Returns True so the caller re-extracts state afterward

        If NOT detected or browser is headless (can't interact):
          - Returns False immediately (no-op)

        Returns
        -------
        bool
            True if CAPTCHA was detected and human was prompted to solve it.
        """
        url_lower = (state.url or "").lower()
        title_lower = (state.page_title or "").lower()

        url_match = any(p in url_lower for p in self._CAPTCHA_URL_PATTERNS)
        title_match = any(p in title_lower for p in self._CAPTCHA_TITLE_PATTERNS)

        if not (url_match or title_match):
            return False

        # Headless browsers can't show the CAPTCHA to the user
        if self.config.environment.headless:
            logger.warning(
                "CAPTCHA detected but browser is headless — cannot interact. "
                "Set environment.headless: false in default.yaml to enable "
                "manual CAPTCHA solving."
            )
            return False

        print("\n" + "=" * 60)
        print("  🔒 CAPTCHA / bot-check detected!")
        print(f"  URL: {state.url}")
        print(f"  Page: {state.page_title}")
        print()
        print("  The browser window is open in front of you.")
        print("  Please solve the CAPTCHA manually, then come back here")
        print("  and press ENTER to let the agent continue.")
        print("=" * 60)

        # Block until human presses Enter
        # Use asyncio to avoid blocking the event loop on Windows
        import asyncio
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, input, "  → Press ENTER when done: ")

        print("  ✅ Resuming agent...\n")
        return True



# ── Entry point ──────────────────────────────────────────────

def main():
    """Run the VLA agent on a task."""
    import argparse

    parser = argparse.ArgumentParser(description="VLA Web Agent Inference")
    parser.add_argument("--url", type=str, required=True, help="Starting URL")
    parser.add_argument("--task", type=str, required=True, help="Task instruction")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--backend", type=str, default="local",
        choices=["local", "groq"],
        help=(
            "Inference backend.  "
            "'local' loads Qwen3-VL on this machine (needs GPU+RAM).  "
            "'groq' routes through the Groq API (needs GROQ_API_KEY, zero local GPU)."
        ),
    )
    parser.add_argument(
        "--groq-model", type=str, default=None,
        help="Override the Groq model name (e.g. llama-3.2-11b-vision-preview).",
    )
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device for local backend (default: cpu; use cuda for GPU).")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--mock", action="store_true", help="Use mock browser")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="inference_output",
                        help="Directory to save step screenshots (default: inference_output)")
    args = parser.parse_args()

    from utils.logging import get_logger
    log = get_logger("vla.agent")

    config = load_config(args.config)

    # Apply --groq-model override
    if args.groq_model:
        config.groq.model = args.groq_model

    # Groq backend: load .env first, then check for the key
    if args.backend == "groq":
        import os
        try:
            from dotenv import load_dotenv
            load_dotenv()  # loads .env from cwd or any parent directory
        except ImportError:
            pass
        if not os.environ.get("GROQ_API_KEY"):
            print(
                "\n⚠️  GROQ_API_KEY not found in environment.\n"
                "   Set it before running:\n"
                "     $env:GROQ_API_KEY='gsk_...'      # PowerShell\n"
                "     export GROQ_API_KEY='gsk_...'    # bash/zsh\n"
                "   Or add it to a .env file in the project root.\n"
            )

    # Setup output directory for screenshots
    output_dir = None
    if args.output_dir:
        from pathlib import Path
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Screenshots will be saved to: {output_dir}")

    agent = VLAAgent(
        config=config,
        device=args.device,
        use_mock=args.mock,
        backend=args.backend,
    )
    agent.output_dir = output_dir
    agent.load_model(checkpoint=args.checkpoint)

    result = asyncio.run(agent.run_task(
        url=args.url,
        task=args.task,
        max_steps=args.max_steps,
    ))

    print(f"\n{'=' * 60}")
    print(f"  Task: {args.task}")
    print(f"  Success: {result['success']}")
    print(f"  Steps: {result['total_steps']}")
    print(f"  Time: {result['total_time_ms']:.0f}ms")
    print(f"  Final URL: {result['final_url']}")
    if result['error']:
        print(f"  Error: {result['error']}")
    print(f"{'=' * 60}")

    # Print step details
    for i, step in enumerate(result['steps']):
        action = step.get('action')
        print(f"\n  Step {i + 1}:")
        print(f"    Action: {action}")
        print(f"    Valid: {step.get('is_valid', False)}")
        print(f"    Latency: {step.get('latency_ms', 0):.0f}ms")


if __name__ == "__main__":
    main()
