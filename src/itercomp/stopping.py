NO_PROGRESS = "no_progress"


def stalled(iteration, accumulated_ids, previous_ids):
    """A follow-up pass that added no evidence leaves the controller prompt unchanged."""
    return iteration > 1 and not (set(accumulated_ids) - set(previous_ids))


def stop_reason(answerable, iteration, max_iterations):
    if answerable:
        return "answerable"
    return "max_iterations" if iteration >= max_iterations else None
