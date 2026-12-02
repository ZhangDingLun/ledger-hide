from hidepilot.synthesis import generate_pool, TEMPLATES
from hidepilot.io import read_jsonl
from hidepilot.program import execute, parse_program
from hidepilot.numeric import close_numeric


def test_valid_synthetic_generation(tmp_path):
    output = tmp_path / 'synthetic.jsonl'
    report = generate_pool(output, per_template=4, seed=10)
    rows = list(read_jsonl(output))
    assert len(rows) == len(TEMPLATES) * 4
    assert report['rejected'] == 0
    for row in rows:
        assert row['synthetic']
        assert not row['official_program_verified']
        assert row['synthetic_program_verified']
        assert close_numeric(execute(parse_program(row['program']))[0], row['answer'])
