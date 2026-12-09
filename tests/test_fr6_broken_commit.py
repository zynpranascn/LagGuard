# FR6 demonstration (report Table 31): a commit with a failing test must stop CI
# before the image is published. This file is removed again by the next commit.
def test_deliberately_broken():
    assert 1 + 1 == 3, "deliberately failing test (FR6 demo)"
