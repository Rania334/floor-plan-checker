from scripts.cascade import CHEAP, STRONG, cascade


def row(i, model, status, cost, ext):
    r = {"id": i, "model": model, "status": status, "cost_usd": cost}
    for n in range(1, 6):
        r[f"R{n}_gt"] = "False" if n == 1 else "True"
        r[f"R{n}_ext"] = ext[n - 1]
    return r


def test_strong_model_runs_only_when_the_cheap_one_fails_the_checks():
    right, wrong = ["False"] + ["True"] * 4, ["True", "False"] + ["True"] * 3
    c = cascade([row("a", CHEAP, "verified", 1, right), row("a", STRONG, "verified", 10, right),
                 row("b", CHEAP, "flagged", 1, wrong), row("b", STRONG, "verified", 10, right)])
    assert c["escalated"] == 1 and c["cost_usd"] == 12
    assert c["agree"] == 10 and c["caught"] == 2 and c["false_alarms"] == 0


def test_a_verified_but_wrong_cheap_answer_is_kept():
    wrong = ["True", "False"] + ["True"] * 3
    c = cascade([row("a", CHEAP, "verified", 1, wrong), row("a", STRONG, "verified", 10, ["False"] + ["True"] * 4)])
    assert c["escalated"] == 0 and c["agree"] == 3 and c["false_alarms"] == 1
