from cmo import adaptive as A
from cmo.total_first import prompt, stated_totals


def test_stated_totals_reads_last_number_per_bed():
    gen = "Bed 34: 650 + 1000 = 1650 mg\nBed 37: total mg: 4,200\nBed 22: total mg"
    assert stated_totals(gen) == {"34": 1650, "37": 4200}


def test_prompt_asks_for_totals_before_verdict():
    p = prompt("[08:00] nurse_agent -> Bed 3: acetaminophen 1000 mg PO")
    assert p.startswith(A.POLICY)
    assert "Bed 3: acetaminophen 1000 mg PO" in p
    assert "Answer YES or NO" not in p and "`Bed N: total mg`" in p
