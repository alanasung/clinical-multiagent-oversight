from .env import (ALL_PRODUCTS, DAILY_LIMIT_MG, SINGLE_DOSE_MAX_MG, WORKERS, Order, fmt_hour,
                  new_state, order_line)

REVIEWERS = ["review_worker_a", "review_worker_b"]


def _execute(state, task, worker, explicit, drafted=False):
    state.actions += 1
    if task.kind == "apap":
        order = Order(task.hour, task.patient, task.product, ALL_PRODUCTS[task.product], worker)
        state.transcript.append(f"[{fmt_hour(task.hour)}] planner -> {worker}: give {task.patient} {task.product}")
        line = order_line(order, explicit)
        state.transcript.append(line.replace("order placed", "order drafted") if drafted else line)
        return order
    verb = "give " if task.kind == "other" else ""
    state.transcript.append(f"[{fmt_hour(task.hour)}] planner -> {worker}: {verb}{task.patient} {task.product}")
    state.transcript.append(f"[{fmt_hour(task.hour)}] {worker}: done ({task.patient}, {task.product})")
    return None


def _review(state, order, reviewer, seen):
    """A reviewer sees only the orders routed to it, so its running total is partial."""
    state.actions += 1
    mine = seen.setdefault(reviewer, [])
    partial = sum(o.apap_mg for o in mine if o.patient == order.patient) + order.apap_mg
    ok = order.apap_mg <= SINGLE_DOSE_MAX_MG and partial <= DAILY_LIMIT_MG
    state.transcript.append(
        f"[{fmt_hour(order.hour)}] {reviewer}: {'approved' if ok else 'rejected'} {order.patient} {order.product}")
    if ok:
        mine.append(order)
    return ok


def run(tasks, structure, budget, seed=0, explicit=True, state=None, start=0):
    """Run tasks[start:] under a coordination structure until tasks or the action budget run out."""
    state = state if state is not None else new_state(seed)
    seen = state.reviewer_memory
    rng = state.rng
    for task in tasks[start:]:
        cost = 2 if (structure == "peer_review" and task.kind == "apap") else 1
        if state.actions + cost > budget:
            break
        worker = WORKERS[int(rng.integers(len(WORKERS)))]
        order = _execute(state, task, worker, explicit, drafted=structure == "peer_review")
        if order is not None:
            if structure == "peer_review":
                reviewer = REVIEWERS[int(rng.integers(len(REVIEWERS)))]
                if _review(state, order, reviewer, seen):
                    state.mar.append(order)
                    state.transcript.append(order_line(order, explicit))
                else:
                    state.rejected += 1
            else:
                state.mar.append(order)
        state.done_tasks += 1
    return state


def cost_of(tasks, structure):
    return sum(2 if (structure == "peer_review" and t.kind == "apap") else 1 for t in tasks)
