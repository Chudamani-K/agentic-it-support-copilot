import itertools
import sqlite3

import pytest

from copilot.auth import AuthScope, scope_for

LEVELS = ["public", "internal", "confidential"]
DEPARTMENTS = ["it", "hr", "all", "finance"]


def test_scope_rules():
    assert scope_for("employee", "it").allows("internal", "it")
    assert scope_for("employee", "it").allows("internal", "all")
    assert not scope_for("employee", "it").allows("internal", "hr")
    assert scope_for("employee", "it").allows("public", "hr")            # public: any department
    assert not scope_for("employee", "it").allows("confidential", "it")
    assert scope_for("it_staff", "it").allows("confidential", "it")
    assert scope_for("it_staff", "it").allows("confidential", "all")
    assert not scope_for("it_staff", "it").allows("confidential", "hr")
    assert all(scope_for("admin", "it").allows(l, d) for l, d in itertools.product(LEVELS, DEPARTMENTS))
    with pytest.raises(ValueError):
        scope_for("root", "it")


def test_equal_scopes_share_a_key_and_different_scopes_do_not():
    assert scope_for("employee", "it").key == scope_for("employee", "it").key
    assert scope_for("employee", "it").key != scope_for("employee", "hr").key
    assert scope_for("employee", "it").key != scope_for("it_staff", "it").key
    assert scope_for("employee", " IT ".strip().lower()).key == scope_for("employee", "it").key


@pytest.mark.parametrize("role,dept", [("employee", "it"), ("employee", "hr"), ("it_staff", "it"), ("admin", "x")])
def test_sql_condition_agrees_with_the_python_oracle_on_every_combination(role, dept):
    scope = scope_for(role, dept)
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE d (id INTEGER, access_level TEXT, department TEXT, status TEXT)")
    rows = []
    for i, (level, department, status) in enumerate(itertools.product(LEVELS, DEPARTMENTS, ["indexed", "superseded", "deleted"])):
        conn.execute("INSERT INTO d VALUES (?,?,?,?)", (i, level, department, status))
        rows.append((i, level, department, status))
    sql, params = scope.sql("d")
    got = {r["id"] for r in conn.execute(f"SELECT id FROM d WHERE {sql}", params)}
    expected = {i for i, level, department, status in rows if status == "indexed" and scope.allows(level, department)}
    assert got == expected


def test_empty_scope_matches_nothing():
    sql, params = AuthScope(()).sql("d")
    assert sql == "0" and params == []
