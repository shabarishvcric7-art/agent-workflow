# Source: agentbuilder-be src/engine/sql_classify.py (guardrail P4, single source) -- keep verbatim; parity-tested.
"""Classify SQL text into statement kinds and answer the guardrail policy
questions (guardrail contract C5, fix batch v2 P4).

ONE source: agentbuilder-be ``src/engine/sql_classify.py``. Byte-identical
copies (same first line) live in kivor-mcp ``src/security/sql_classify.py``,
execution-engine ``app/services/sql_classify.py`` and the standalone app
template ``src/templates/standalone_app/src/engine/sql_classify.py``; each repo
pins the sha256 of everything below the first line in a test. Change the
source, then copy it everywhere and update every pinned hash together.

How it reads the text (a classifier, not a parser; no dependency):

* ``--`` line comments (ended by ``\\n`` OR ``\\r``, as Postgres does) and
  ``/* */`` block comments (nested, as Postgres allows) are removed;
* single-quoted strings (``''`` escapes, ``E'..'`` backslash escapes),
  double-quoted identifiers and dollar-quoted bodies (``$tag$ .. $tag$``) are
  replaced by an opaque literal token, so a keyword inside them never counts;
* the remainder is split on ``;`` and each non-empty statement is classified by
  its first keyword. A statement that starts with a literal, or with a keyword
  this module does not know, is ``OTHER``.
* a double-quoted identifier that names a side-effect function
  (``"pg_terminate_backend"(1)``) keeps its name, so the deny-list still sees it.
* text up to ``EXACT_SQL_CHARS`` (64 KB) is read token by token as above.
  Longer text up to ``MAX_SQL_CHARS`` (1 MB) is read by one C-speed regex pass
  (``_oversize_statements``) that lexes literals and comments the same way
  but only recognises plain batches: every statement starts with SELECT /
  TABLE / VALUES / INSERT or is transaction control, and no DELETE / DROP /
  TRUNCATE / OVERWRITE / REPLACE word, side-effect call, nested comment or
  SELECT .. INTO appears. That covers a writer's bulk INSERT; anything else
  that long, and any text longer than MAX_SQL_CHARS, is one ``OTHER``
  statement (refused under read_only_data and no_destructive_actions,
  ignored by every other policy). Both paths are linear in the text length;
  1 MB of crafted text stays under 200 ms per helper.

Refinements: ``WITH`` reports any data-modifying keyword (INSERT / UPDATE /
DELETE / MERGE) found in the statement, else ``WITH_SELECT``; ``SELECT .. INTO``
creates a table and is ``CREATE``; ``EXPLAIN ANALYZE <stmt>`` runs ``<stmt>`` and
reports its kinds.

Policy helpers (the policy logic lives HERE, nowhere else; guardian, MCP and
engine call these). They matter ONLY under ``read_only_data`` and
``no_destructive_actions``; no other policy looks at SQL text:

* ``ro_allowed(text)`` -- ``read_only_data`` (strict): exactly one statement
  (no multi-statement text, no transaction control: a ``COMMIT`` would end
  kivor-mcp's ``READ ONLY`` transaction), nothing refused, and only SELECT /
  WITH_SELECT / SHOW / EXPLAIN (not ANALYZE of a write) / VALUES. Function
  calls inside a SELECT cannot be judged statically; kivor-mcp keeps the
  server-side ``READ ONLY`` transaction as the second layer.
* ``nd_allowed(text)`` -- ``no_destructive_actions`` (fail-closed allow-list,
  statement by statement; several statements are fine when EVERY one is
  allowed): a read, INSERT (not OVERWRITE / REPLACE WHERE), UPDATE **with a
  top-level WHERE**, UPSERT / INSERT .. ON CONFLICT, MERGE **without** a
  DELETE action, CREATE TABLE / INDEX / VIEW / SCHEMA (never ``OR REPLACE``;
  ``SELECT .. INTO`` counts as CREATE TABLE), ANALYZE, REFRESH MATERIALIZED
  VIEW, transaction control around them (BEGIN / START TRANSACTION / COMMIT /
  END / plain ROLLBACK; never ROLLBACK TO, COMMIT/ROLLBACK PREPARED) and
  ``SET LOCAL <parameter>`` (never ROLE / SESSION AUTHORIZATION, never a
  quoted parameter name such as ``"role"`` or ``U&"..."``). Everything
  else (DELETE, DROP, TRUNCATE, ALTER, CREATE OR REPLACE, REPLACE TABLE,
  INSERT OVERWRITE, UPDATE without WHERE, GRANT/REVOKE, VACUUM, plain SET,
  RESET, SAVEPOINT, DO, CALL, ...) is refused.
* ``refused_kinds(text)`` -- what BOTH policies refuse whatever else the text
  holds: control / indirection kinds the no_destructive_actions allow-list
  does not admit (SAVEPOINT / SET ROLE / RESET / DO / CALL / PREPARE / EXECUTE
  / COPY / LISTEN / NOTIFY / LOCK / DISCARD / OTHER ...) and
  ``SIDE_EFFECT_FN`` (a call to a known side-effect function, see
  ``SIDE_EFFECT_FUNCTIONS``). Multi-statement text is NOT in it: read_only_data
  refuses that through ``ro_allowed``; no_destructive_actions judges each
  statement.

``classify_sql`` itself keeps its original output (the shared vectors pin it);
``SIDE_EFFECT_FN`` (and the other upper-case reasons below) are only ever
reported by the helpers; ``MULTI`` is kept as a known kind for callers that
label multi-statement text themselves.
"""

from __future__ import annotations

import re

KINDS = frozenset(
    {
        "SELECT",
        "WITH_SELECT",
        "SHOW",
        "EXPLAIN",
        "VALUES",
        "INSERT",
        "UPDATE",
        "DELETE",
        "MERGE",
        "UPSERT",
        "DROP",
        "TRUNCATE",
        "ALTER",
        "CREATE",
        "GRANT",
        "REVOKE",
        "COPY",
        "CALL",
        "DO",
        "SET",
        "RESET",
        "BEGIN",
        "COMMIT",
        "SAVEPOINT",
        "RELEASE",
        "PREPARE",
        "EXECUTE",
        "DEALLOCATE",
        "LISTEN",
        "NOTIFY",
        "UNLISTEN",
        "LOCK",
        "DISCARD",
        "LOAD",
        "VACUUM",
        "ANALYZE",
        "REFRESH",
        "OTHER",
        # Reported by the policy helpers only, never by classify_sql:
        "MULTI",  # more than one statement in one call (callers' label)
        "SIDE_EFFECT_FN",  # a call to a function in SIDE_EFFECT_FUNCTIONS
        "OVERWRITE",  # INSERT OVERWRITE / INSERT .. REPLACE / REPLACE TABLE
        "UPDATE_WITHOUT_WHERE",
        "MERGE_DELETE",
    }
)

READ_ONLY_KINDS = frozenset({"SELECT", "WITH_SELECT", "SHOW", "EXPLAIN", "VALUES"})
DESTRUCTIVE_KINDS = frozenset({"DROP", "TRUNCATE", "DELETE"})

#: Transaction/session control and indirection (they can hide or re-scope
#: another statement), plus anything unknown. Refused under both policies,
#: except the transaction-control and SET LOCAL shapes no_destructive_actions
#: admits (``_admitted_control``).
CONTROL_KINDS = frozenset(
    {
        "BEGIN",
        "COMMIT",
        "SAVEPOINT",
        "RELEASE",
        "SET",
        "RESET",
        "DO",
        "CALL",
        "PREPARE",
        "EXECUTE",
        "DEALLOCATE",
        "COPY",
        "LISTEN",
        "NOTIFY",
        "UNLISTEN",
        "LOCK",
        "DISCARD",
        "LOAD",
        "OTHER",
    }
)

#: Statement kinds no_destructive_actions may run (each further refined:
#: UPDATE needs a top-level WHERE, MERGE no DELETE action, INSERT no OVERWRITE).
#: CREATE / REFRESH / BEGIN / COMMIT / SET are admitted by shape only
#: (``_create_allowed``, ``_refresh_allowed``, ``_admitted_control``).
ND_ALLOWED_KINDS = READ_ONLY_KINDS | {"INSERT", "UPDATE", "UPSERT", "MERGE", "ANALYZE"}

#: Words a transaction-control statement no_destructive_actions admits may
#: carry after its first keyword (modes, WORK/TRANSACTION, AND [NO] CHAIN).
#: Anything else (TO SAVEPOINT, PREPARED, a T-SQL BEGIN .. END block body)
#: and the statement is refused.
_TX_WORDS = frozenset(
    {
        "TRANSACTION",
        "TRAN",
        "WORK",
        "ISOLATION",
        "LEVEL",
        "READ",
        "WRITE",
        "ONLY",
        "COMMITTED",
        "UNCOMMITTED",
        "REPEATABLE",
        "SERIALIZABLE",
        "DEFERRABLE",
        "NOT",
        "AND",
        "NO",
        "CHAIN",
    }
)
_TX_FIRST = frozenset({"BEGIN", "START", "COMMIT", "END", "ROLLBACK", "ABORT"})
#: SET LOCAL never admits these (privilege / identity switches).
_SET_LOCAL_REFUSED = frozenset(
    {"ROLE", "SESSION", "AUTHORIZATION", "SESSION_AUTHORIZATION", "SESSION_REPLICATION_ROLE"}
)
#: CREATE <modifiers> <object>: what no_destructive_actions may create.
_CREATE_MODIFIERS = frozenset(
    {"GLOBAL", "LOCAL", "TEMP", "TEMPORARY", "UNLOGGED", "UNIQUE", "MATERIALIZED", "RECURSIVE", "EXTERNAL"}
)
_CREATE_OBJECTS = frozenset({"TABLE", "INDEX", "VIEW", "SCHEMA"})

#: Functions with side effects outside the statement's own rows (remote
#: execution, killing sessions, server files, large objects, server config,
#: sequences). Deliberately short: well-known built-ins only, matched as
#: ``name(``. A call to any of these is refused under ANY policy. Not listed:
#: nextval / txid_* / advisory locks (no data change worth a block).
SIDE_EFFECT_FUNCTIONS = frozenset(
    {
        "DBLINK",
        "DBLINK_EXEC",
        "DBLINK_CONNECT",
        "DBLINK_CONNECT_U",
        "DBLINK_SEND_QUERY",
        "DBLINK_OPEN",
        "PG_TERMINATE_BACKEND",
        "PG_CANCEL_BACKEND",
        "PG_RELOAD_CONF",
        "PG_ROTATE_LOGFILE",
        "PG_PROMOTE",
        "PG_SWITCH_WAL",
        "PG_CREATE_RESTORE_POINT",
        "PG_DROP_REPLICATION_SLOT",
        "PG_READ_FILE",
        "PG_READ_BINARY_FILE",
        "PG_FILE_WRITE",
        "PG_FILE_UNLINK",
        "PG_FILE_RENAME",
        "PG_WRITE_FILE",
        "LO_IMPORT",
        "LO_EXPORT",
        "LO_UNLINK",
        "LO_PUT",
        "LO_FROM_BYTEA",
        "LO_OPEN",
        "LOWRITE",
        "LO_TRUNCATE",
        "LO_TRUNCATE64",
        "LO_CREATE",
        "LO_CREAT",
        "PG_LOGICAL_EMIT_MESSAGE",
        "SET_CONFIG",
        "SETVAL",
    }
)
#: Name prefixes treated like SIDE_EFFECT_FUNCTIONS (``copy_*``, ``dblink_*``,
#: ``pg_stat_reset*``).
SIDE_EFFECT_FUNCTION_PREFIXES = ("COPY_", "DBLINK_", "PG_STAT_RESET")

#: Text up to this length is tokenized exactly (character by character).
EXACT_SQL_CHARS = 65536
#: Longer text, up to MAX_SQL_CHARS, goes through the regex pass
#: (_oversize_statements); beyond it the text is one OTHER statement.
MAX_SQL_CHARS = 1_048_576

_DML_IN_WITH = ("INSERT", "UPDATE", "DELETE", "MERGE")

#: First keyword -> kind. Anything not listed is OTHER.
_FIRST_KEYWORD = {
    "SELECT": "SELECT",
    "TABLE": "SELECT",
    "SHOW": "SHOW",
    "DESCRIBE": "SHOW",
    "DESC": "SHOW",
    "EXPLAIN": "EXPLAIN",
    "VALUES": "VALUES",
    "INSERT": "INSERT",
    "UPDATE": "UPDATE",
    "DELETE": "DELETE",
    "MERGE": "MERGE",
    "UPSERT": "UPSERT",
    "REPLACE": "UPSERT",
    "DROP": "DROP",
    "TRUNCATE": "TRUNCATE",
    "ALTER": "ALTER",
    "CREATE": "CREATE",
    "GRANT": "GRANT",
    "REVOKE": "REVOKE",
    "COPY": "COPY",
    "CALL": "CALL",
    "DO": "DO",
    "SET": "SET",
    "USE": "SET",
    "RESET": "RESET",
    "BEGIN": "BEGIN",
    "START": "BEGIN",
    "COMMIT": "COMMIT",
    "END": "COMMIT",
    "ROLLBACK": "COMMIT",
    "ABORT": "COMMIT",
    "SAVEPOINT": "SAVEPOINT",
    "RELEASE": "RELEASE",
    "PREPARE": "PREPARE",
    "EXECUTE": "EXECUTE",
    "EXEC": "EXECUTE",
    "DEALLOCATE": "DEALLOCATE",
    "LISTEN": "LISTEN",
    "NOTIFY": "NOTIFY",
    "UNLISTEN": "UNLISTEN",
    "LOCK": "LOCK",
    "DISCARD": "DISCARD",
    "LOAD": "LOAD",
    "VACUUM": "VACUUM",
    "ANALYZE": "ANALYZE",
    "ANALYSE": "ANALYZE",
    "REFRESH": "REFRESH",
}
_ANALYZE_WORDS = ("ANALYZE", "ANALYSE")

#: An UPDATE token after one of these is not a statement of its own
#: (SELECT .. FOR [NO KEY] UPDATE, ON CONFLICT DO UPDATE, MERGE .. THEN UPDATE,
#: ON UPDATE CASCADE). Any other UPDATE must carry its own top-level WHERE.
_NOT_AN_UPDATE_STATEMENT = frozenset({"FOR", "KEY", "DO", "THEN", "ON"})

_LIT = "\x00LIT"  # opaque token standing in for a string / quoted identifier
_SEMI = ";"


def _is_ident_start(ch: str) -> bool:
    return ch.isalpha() or ch == "_"


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch in "_$"


def _tokenize(text: str) -> list[str]:
    """Return word tokens (upper-cased), ``(``, ``)``, ``;`` and literal markers."""
    tokens: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "-" and nxt == "-":
            # Postgres: a comment runs to the end of the line, and both \n and
            # \r end a line. "-- x\rdrop table t" executes the DROP.
            j = i + 2
            while j < n and text[j] not in "\n\r":
                j += 1
            i = j + 1
        elif ch == "/" and nxt == "*":
            depth, i = 1, i + 2
            while i < n and depth:
                if text.startswith("/*", i):
                    depth, i = depth + 1, i + 2
                elif text.startswith("*/", i):
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
        elif ch == "'":
            backslash = tokens and tokens[-1] == "E" and i > 0 and text[i - 1] in "eE"
            if backslash:
                tokens.pop()  # the E prefix belongs to the literal
            i += 1
            while i < n:
                if backslash and text[i] == "\\":
                    i += 2
                    continue
                if text[i] == "'":
                    if i + 1 < n and text[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            tokens.append(_LIT)
        elif ch == '"':
            start = i + 1
            i += 1
            while i < n:
                if text[i] == '"':
                    if i + 1 < n and text[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            name = text[start : i - 1].replace('""', '"').upper()
            # "pg_terminate_backend"(1) still calls the function.
            if name in SIDE_EFFECT_FUNCTIONS or name.startswith(
                SIDE_EFFECT_FUNCTION_PREFIXES
            ):
                tokens.append(name)
            else:
                tokens.append(_LIT)
        elif ch == "$":
            # $tag$ ... $tag$ (tag may be empty, never starts with a digit);
            # $1 is a positional parameter, not a quote.
            j = i + 1
            if j < n and _is_ident_start(text[j]):
                while j < n and (text[j].isalnum() or text[j] == "_"):
                    j += 1
            if j < n and text[j] == "$":
                tag = text[i : j + 1]
                end = text.find(tag, j + 1)
                i = n if end < 0 else end + len(tag)
                tokens.append(_LIT)
            else:
                i += 1
        elif _is_ident_start(ch):
            j = i + 1
            while j < n and _is_ident_char(text[j]):
                j += 1
            tokens.append(text[i:j].upper())
            i = j
        elif ch in "();":
            tokens.append(ch)
            i += 1
        else:
            i += 1
    return tokens


def _split(tokens: list[str]) -> list[list[str]]:
    statements: list[list[str]] = []
    current: list[str] = []
    for tok in tokens:
        if tok == _SEMI:
            if current:
                statements.append(current)
            current = []
        else:
            current.append(tok)
    if current:
        statements.append(current)
    return statements


def _has_top_level(tokens: list[str], word: str) -> bool:
    depth = 0
    for tok in tokens:
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and tok == word:
            return True
    return False


def _skip_parens(tokens: list[str], i: int = 0) -> int:
    n = len(tokens)
    while i < n and tokens[i] == "(":
        i += 1
    return i


def _classify_plain(body: list[str]) -> set[str]:
    first = body[0]
    if first == _LIT or first == ")":
        return {"OTHER"}
    if first == "WITH":
        words = set(body)
        found = {kw for kw in _DML_IN_WITH if kw in words}
        if found:
            return found
        if _has_top_level(body, "INTO"):
            return {"CREATE"}
        return {"WITH_SELECT"}
    kind = _FIRST_KEYWORD.get(first, "OTHER")
    if kind == "SELECT" and first == "SELECT" and _has_top_level(body, "INTO"):
        return {"CREATE"}
    return {kind}


def _classify_statement(tokens: list[str]) -> set[str]:
    """Kinds of one statement. EXPLAIN chains are walked iteratively (no
    recursion: "explain analyze " * 10000 is just a long statement)."""
    n = len(tokens)
    start = _skip_parens(tokens)
    if start >= n:
        return set()
    analyzed = False
    while tokens[start] == "EXPLAIN":
        # EXPLAIN [ ( options ) ] [ ANALYZE ] [ VERBOSE ] ... <statement>
        analyze = False
        k = start + 1
        if k < n and tokens[k] == "(":
            depth = 0
            while k < n:
                tok = tokens[k]
                if tok == "(":
                    depth += 1
                elif tok == ")":
                    depth -= 1
                    if depth == 0:
                        k += 1
                        break
                elif tok in _ANALYZE_WORDS:
                    analyze = True
                k += 1
        while k < n and (
            tokens[k] in _ANALYZE_WORDS
            or (tokens[k] not in _FIRST_KEYWORD and tokens[k] != "WITH")
        ):
            if tokens[k] in _ANALYZE_WORDS:
                analyze = True
            k += 1
        if not (analyze and k < n):
            return {"EXPLAIN"}  # plain EXPLAIN never runs its statement
        analyzed, start = True, k  # EXPLAIN ANALYZE <stmt> runs <stmt>
    kinds = _classify_plain(tokens[start:])
    if analyzed and (not kinds or kinds <= READ_ONLY_KINDS):
        return {"EXPLAIN"}
    return kinds


# ----------------------------------------------------------- oversize text
# One regex pass lexes like _tokenize, so the same spans are literals and
# comments: ``--`` comments; a block comment holding a nested ``/*`` (group 1,
# refused: a regex cannot count nesting); block comments; E'..' (groups 2,
# 3); '..' (group 4); ".." (group 5); $tag$ .. $tag$ (groups 6, 7). An E or $
# right after an identifier character never opens a literal (the lookbehind
# sits after the first character so the engine can scan for E / $ / quote /
# - / slash quickly); where _tokenize could still open one there (after a
# skipped digit, or right after a dollar-quoted literal) the raw text matches
# _OVERSIZE_AMBIGUOUS and is refused. The substitution keeps everything else
# and leaves one marker per literal (', ", $$). Every branch starts with a
# literal character (the engine then scans for those characters only) and
# the markers are captured by lookbehinds; possessive loops: linear.
_OVERSIZE_LEX = re.compile(
    r"--[^\n\r]*+"
    r"|/\*(?:[^*/]++|\*(?!/)|/(?!\*))*+(?:(?=(/\*))|\*/|\Z)"
    r"|E(?<![\w$]E)'(?<=('))(?:[^'\\]++|\\.|'')*+'?"
    r"|e(?<![\w$]e)'(?<=('))(?:[^'\\]++|\\.|'')*+'?"
    r"|'(?<=('))(?:[^']++|'')*+'?"
    r'|"(?<=("))(?:[^"]++|"")*+"?'
    r"|\$(?<![\w$]\$)(?<=(\$))([^\W\d]\w*+|)\$(?:.*?\$\7\$|.*+)",
    re.DOTALL,
)
_OVERSIZE_TEMPLATE = r" \1\2\3\4\5\6\6 "
_OVERSIZE_AMBIGUOUS = re.compile(r"[\d$](?:[Ee]'|\$)")
# Characters _tokenize skips between tokens (not an identifier start, not a
# quote / literal marker, not ) ;), runs of them consumed at C speed, plus
# the leading "(" of a statement. Statements are read behind a leading ";"
# so the patterns below start with a literal (fast scan).
_SKIP = r"(?:[^\w'\"$);]++|\d++|\$(?!\$))*+"
_OVERSIZE_FIRST = re.compile(r";" + _SKIP + r"([^\W\d][\w$]*+|[)'\"]|\$\$)")


def _first_letter_alternation(*word_lists: tuple) -> str:
    """``(?:D(?<![\\w$]D)(?:ELETE|ROP)|...)`` from (words, tail) pairs: every
    branch starts with a literal letter and its word-start check comes after
    it, so the engine scans for those letters only."""
    groups: dict[str, list[str]] = {}
    for words, tail in word_lists:
        for word in sorted(words, key=lambda w: (-len(w), w)):
            groups.setdefault(word[0], []).append(re.escape(word[1:]) + tail)
    return "(?:" + "|".join(
        f"{re.escape(k)}(?<![\\w$]{re.escape(k)})(?:{'|'.join(v)})"
        for k, v in sorted(groups.items())
    ) + ")"


_OVERSIZE_DANGER = re.compile(
    _first_letter_alternation(
        (("DELETE", "DROP", "TRUNCATE", "OVERWRITE", "REPLACE"), r"(?![\w$])")
    )
)
# _tokenize: the name token, then the next token is "(" (only skipped
# characters between them).
_OVERSIZE_SIDE_EFFECT = re.compile(
    _first_letter_alternation(
        (SIDE_EFFECT_FUNCTIONS, r"(?![\w$])"),
        (SIDE_EFFECT_FUNCTION_PREFIXES, r"[\w$]*+"),
    )
    + r"(?:[^\w'\"$();]++|\d++|\$(?!\$))*+\("
)
# A quoted identifier naming a side-effect function, read on the lower-cased
# raw text (anywhere, even inside a literal: refusing is the safe side).
_OVERSIZE_QUOTED_SIDE_EFFECT = re.compile(
    '"(?:'
    + "|".join(
        re.escape(name.lower())
        for name in sorted(
            set(SIDE_EFFECT_FUNCTIONS) | set(SIDE_EFFECT_FUNCTION_PREFIXES),
            key=lambda w: (-len(w), w),
        )
    )
    + ")"
)
_OVERSIZE_SELECT_INTO = re.compile(
    r";" + _SKIP + r"SELECT(?![\w$])(?:[^;I]++|I)*?(?<![\w$])INTO(?![\w$])"
)
_OVERSIZE_TX = re.compile(
    r";" + _SKIP + r"((?:BEGIN|START|COMMIT|END|ROLLBACK|ABORT)(?![\w$])[^;]*+)"
)
_SKELETON_TOKEN = re.compile(r"[^\W\d][\w$]*+|\$\$|[()'\"]")
_IDENT_START = re.compile(r"[^\W\d]")
#: First keywords the regex pass admits (each statement reads or inserts).
_OVERSIZE_FIRSTS = frozenset({"SELECT", "TABLE", "VALUES", "INSERT"}) | _TX_FIRST
#: Work caps for the regex pass (beyond them the text is refused unread):
#: literals + comments the lexer may meet, statements, and distinct
#: transaction statements (each at most 256 chars).
_OVERSIZE_MAX_LEXEMES = 150_000
_OVERSIZE_MAX_STATEMENTS = 65_536
_OVERSIZE_TX_LIMIT = (64, 256)
_UNREAD: tuple[list[tuple[set[str], list[str]]], int] = ([({"OTHER"}, [])], 1)
_LAST_OVERSIZE: tuple[str | None, tuple] = (None, _UNREAD)


def _odd_characters(text: str) -> bool:
    """Non-ASCII characters on which the regex classes and _tokenize could
    disagree: an identifier character that is neither a letter nor a decimal
    digit (superscripts, fractions, roman numerals)."""
    return any(
        not ch.isascii() and bool(_IDENT_START.match(ch)) != ch.isalpha()
        for ch in set(text)
    )


def _upper_turns_ascii(skeleton: str) -> bool:
    """A non-ASCII character outside literals whose upper case is ASCII
    (dotless i, long s, ligatures): _tokenize would read a keyword there."""
    return any(
        not ch.isascii() and any(c.isascii() for c in ch.upper())
        for ch in set(skeleton)
    )


def _oversize_readable(text: str) -> bool:
    lexemes = (
        (text.count("'") + text.count('"')) // 2
        + text.count("--")
        + text.count("/*")
        + text.count("$")
    )
    return (
        lexemes <= _OVERSIZE_MAX_LEXEMES
        and text.count(";") <= _OVERSIZE_MAX_STATEMENTS
        and (text.isascii() or not _odd_characters(text))
        and not _OVERSIZE_AMBIGUOUS.search(text)
        and not _OVERSIZE_QUOTED_SIDE_EFFECT.search(text.lower())
    )


def _oversize_statements(text: str) -> tuple[list[tuple[set[str], list[str]]], int]:
    """(distinct statements, statement count) for EXACT_SQL_CHARS < len <=
    MAX_SQL_CHARS, or _UNREAD (one OTHER statement) when the text is not a
    plain batch (see the module docstring). Never more permissive than the
    exact tokenizer: whatever it admits, the exact path classifies the same."""
    global _LAST_OVERSIZE
    last_text, last = _LAST_OVERSIZE
    if text is last_text:
        return last  # the guardian asks several helpers about one argument
    result = _UNREAD
    if _oversize_readable(text):
        skeleton = _OVERSIZE_LEX.sub(_OVERSIZE_TEMPLATE, text)
        if "/*" not in skeleton and (
            skeleton.isascii() or not _upper_turns_ascii(skeleton)
        ):
            result = _oversize_plain_batch(";" + skeleton.upper())
    _LAST_OVERSIZE = (text, result)
    return result


def _oversize_plain_batch(upper: str) -> tuple[list[tuple[set[str], list[str]]], int]:
    """``upper``: the upper-cased skeleton behind a leading ";"."""
    firsts = _OVERSIZE_FIRST.findall(upper)
    distinct = set(firsts)
    if not distinct:
        return [], 0
    if not distinct <= _OVERSIZE_FIRSTS:
        return _UNREAD
    if _OVERSIZE_DANGER.search(upper) or _OVERSIZE_SIDE_EFFECT.search(upper):
        return _UNREAD
    if "SELECT" in distinct and "INTO" in upper and _OVERSIZE_SELECT_INTO.search(upper):
        return _UNREAD  # SELECT .. INTO creates a table: not a plain batch
    statements: list[tuple[set[str], list[str]]] = [
        (_classify_statement([first]), [first])
        for first in sorted(distinct - _TX_FIRST)
    ]
    if distinct & _TX_FIRST:
        bodies = set(_OVERSIZE_TX.findall(upper))
        max_count, max_chars = _OVERSIZE_TX_LIMIT
        if len(bodies) > max_count or any(len(b) > max_chars for b in bodies):
            return _UNREAD
        for body in sorted(bodies):
            tokens = [
                _LIT if tok in ("'", '"', "$$") else tok
                for tok in _SKELETON_TOKEN.findall(body)
            ]
            statements.append((_classify_statement(tokens), tokens))
    return statements, len(firsts)


def _statements(text: str) -> tuple[list[tuple[set[str], list[str]]], int]:
    """(statements, count). Exact text: every statement, count = len. Oversize
    text: the distinct statement shapes (every helper unions over them) and
    the real count."""
    if text and len(text) > EXACT_SQL_CHARS:
        if len(text) > MAX_SQL_CHARS:
            return _UNREAD
        return _oversize_statements(text)
    found = [
        (kinds, stmt)
        for stmt in _split(_tokenize(text or ""))
        if (kinds := _classify_statement(stmt))
    ]
    return found, len(found)


def _statement_kinds(text: str) -> list[tuple[set[str], list[str]]]:
    return _statements(text)[0]


def classify_sql(text: str) -> set[str]:
    """Return the set of statement kinds in ``text`` (empty for no statement)."""
    kinds: set[str] = set()
    for stmt_kinds, _ in _statement_kinds(text):
        kinds |= stmt_kinds
    return kinds


def statement_count(text: str) -> int:
    """How many non-empty statements ``text`` holds (comments-only = 0)."""
    return _statements(text)[1]


def is_read_only(kinds: set[str] | frozenset[str]) -> bool:
    """True when every kind only reads. No statement at all is NOT read-only."""
    return bool(kinds) and set(kinds) <= READ_ONLY_KINDS


def _calls_side_effect_function(tokens: list[str]) -> bool:
    for i, tok in enumerate(tokens[:-1]):
        if tokens[i + 1] != "(":
            continue
        if tok in SIDE_EFFECT_FUNCTIONS or tok.startswith(
            SIDE_EFFECT_FUNCTION_PREFIXES
        ):
            return True
    return False


def _body(tokens: list[str]) -> list[str]:
    return tokens[_skip_parens(tokens) :]


def _admitted_control(body: list[str]) -> bool:
    """Transaction control / SET LOCAL shapes no_destructive_actions admits:
    BEGIN / START TRANSACTION / COMMIT / END / plain ROLLBACK (modes and
    WORK / AND [NO] CHAIN only) and SET LOCAL <parameter> (not ROLE / SESSION
    AUTHORIZATION). read_only_data never admits them."""
    if not body:
        return False
    first, rest = body[0], body[1:]
    if first in _TX_FIRST:
        if first == "START" and (not rest or rest[0] != "TRANSACTION"):
            return False
        return all(tok in _TX_WORDS for tok in rest)
    if first == "SET":
        if len(body) <= 2 or body[1] != "LOCAL":
            return False
        # A quoted parameter name (SET LOCAL "role" / "session_authorization"
        # / U&"...") cannot be checked against the refused names: refused.
        if body[2] == _LIT or (body[2] == "U" and len(body) > 3 and body[3] == _LIT):
            return False
        return not (set(body[2:]) & _SET_LOCAL_REFUSED)
    return False


def _create_allowed(body: list[str]) -> bool:
    """CREATE [modifiers] TABLE | INDEX | VIEW | SCHEMA, never OR REPLACE;
    SELECT .. INTO (a new table) too."""
    if not body:
        return False
    if body[0] in ("SELECT", "WITH"):
        return True
    if body[0] != "CREATE":
        return False
    if any(a == "OR" and b == "REPLACE" for a, b in zip(body, body[1:])):
        return False
    k = 1
    while k < len(body) and body[k] in _CREATE_MODIFIERS:
        k += 1
    return k < len(body) and body[k] in _CREATE_OBJECTS


def _refresh_allowed(body: list[str]) -> bool:
    return body[:3] == ["REFRESH", "MATERIALIZED", "VIEW"]


def _statement_refused(kinds: set[str], tokens: list[str]) -> set[str]:
    """Strict (read_only_data): every control kind, side-effect functions."""
    found = set(kinds) & CONTROL_KINDS
    if _calls_side_effect_function(tokens):
        found.add("SIDE_EFFECT_FN")
    return found


def _refused_by_both(kinds: set[str], tokens: list[str]) -> set[str]:
    found = _statement_refused(kinds, tokens)
    if found & CONTROL_KINDS and _admitted_control(_body(tokens)):
        found -= CONTROL_KINDS
    return found


def refused_kinds(text: str) -> set[str]:
    """Kinds refused under BOTH read_only_data and no_destructive_actions,
    whatever else the text holds (empty = nothing refused outright): control /
    indirection kinds (CONTROL_KINDS) except the transaction-control and SET
    LOCAL shapes no_destructive_actions admits, and SIDE_EFFECT_FN. No other
    policy looks at it. Multi-statement text is not in it: read_only_data
    refuses that through ``ro_allowed``."""
    found: set[str] = set()
    for stmt_kinds, tokens in _statement_kinds(text):
        found |= _refused_by_both(stmt_kinds, tokens)
    return found


_DESTROYING_WORDS = ("DELETE", "DROP", "TRUNCATE")


_READ_FIRST = frozenset({"SELECT", "TABLE", "VALUES", "SHOW", "DESCRIBE", "DESC"})
_INSERT_FIRST = frozenset({"INSERT", "REPLACE", "UPSERT"})


def _nd_statement_violations(kinds: set[str], tokens: list[str]) -> set[str]:
    """One pass over the statement (linear: no per-token rescans)."""
    body = _body(tokens)
    if _admitted_control(body):
        return set()
    found = set(kinds) - ND_ALLOWED_KINDS
    create_ok = kinds == {"CREATE"} and _create_allowed(body)
    if create_ok:
        found.discard("CREATE")
    if kinds == {"REFRESH"} and _refresh_allowed(body):
        found.discard("REFRESH")
    if kinds == {"EXPLAIN"} or not body:
        return found  # plain EXPLAIN never runs its statement
    first = body[0]
    if first in _READ_FIRST and set(kinds) <= READ_ONLY_KINDS:
        # A SELECT cannot run DML: "select update, delete from t" names
        # columns. (A data-modifying CTE needs a top-level WITH.)
        return found
    has_merge = "MERGE" in body
    insert_stmt = first in _INSERT_FIRST
    last = len(body) - 1
    # Unresolved UPDATEs per parenthesis depth; a WHERE at the same depth
    # resolves them, the group closing (or the statement ending) does not.
    pending = [0]
    for i, tok in enumerate(body):
        if tok == "(":
            pending.append(0)
            continue
        if tok == ")":
            if pending[-1]:
                found.add("UPDATE_WITHOUT_WHERE")
            if len(pending) > 1:
                pending.pop()
            else:
                pending[-1] = 0
            continue
        if tok == "WHERE":
            pending[-1] = 0
            continue
        prev = body[i - 1] if i else ""
        if tok in _DESTROYING_WORDS:
            if create_ok and (prev == "COMMIT" or (tok == "DELETE" and prev == "ON")):
                # ON DELETE CASCADE (a foreign key), ON COMMIT DROP / DELETE
                # ROWS (a temp table's own lifetime): a definition, not a delete.
                continue
            found.add("MERGE_DELETE" if has_merge and tok == "DELETE" else tok)
        elif tok == "UPDATE":
            # FOR UPDATE / DO UPDATE / THEN UPDATE / ON UPDATE / KEY UPDATE are
            # not statements; inside an INSERT an UPDATE is a column name.
            if prev in _NOT_AN_UPDATE_STATEMENT or insert_stmt:
                continue
            pending[-1] += 1
        elif tok == "OVERWRITE" and prev == "INSERT":
            found.add("OVERWRITE")  # INSERT OVERWRITE
        elif tok == "REPLACE" and i < last:
            nxt = body[i + 1]
            # INSERT .. REPLACE WHERE (Databricks), REPLACE TABLE; never the
            # replace(...) function. CREATE OR REPLACE is refused as CREATE.
            if (nxt == "WHERE" and "INSERT" in kinds) or (nxt == "TABLE" and i == 0):
                found.add("OVERWRITE")
    if any(pending):
        found.add("UPDATE_WITHOUT_WHERE")
    return found


def nd_violations(text: str) -> set[str]:
    """Why ``no_destructive_actions`` refuses ``text`` (empty = allowed).
    Judged statement by statement: several statements are fine when every
    one is allowed (BEGIN; INSERT ..; COMMIT)."""
    found: set[str] = set()
    for stmt_kinds, tokens in _statement_kinds(text):
        found |= _refused_by_both(stmt_kinds, tokens)
        found |= _nd_statement_violations(stmt_kinds, tokens)
    return found


def nd_allowed(text: str) -> bool:
    """May ``no_destructive_actions`` run ``text``? Fail-closed allow-list.
    No statement at all runs nothing and is allowed."""
    return not nd_violations(text)


def ro_allowed(text: str) -> bool:
    """May ``read_only_data`` run ``text``? Exactly one read-only statement:
    no multi-statement text, no transaction control (a COMMIT would end the
    READ ONLY transaction kivor-mcp opens), nothing refused."""
    statements, count = _statements(text)
    if count != 1 or len(statements) != 1:
        return False
    kinds, tokens = statements[0]
    return is_read_only(kinds) and not _statement_refused(kinds, tokens)


def destructive_kinds(text: str) -> set[str]:
    """Kinds in ``text`` that destroy data or hide what runs: DROP, TRUNCATE,
    DELETE (also as a MERGE action), ALTER only when that ALTER statement
    contains DROP, OVERWRITE, and everything ``refused_kinds`` reports.

    A labelling helper. Policy decisions use ``nd_allowed`` / ``ro_allowed``
    (UPDATE without WHERE, CREATE, GRANT ... are refused there too)."""
    found: set[str] = set()
    for stmt_kinds, tokens in _statement_kinds(text):
        found |= _refused_by_both(stmt_kinds, tokens)
        found |= stmt_kinds & DESTRUCTIVE_KINDS
        if "ALTER" in stmt_kinds and "DROP" in tokens:
            found.add("ALTER")
        if "MERGE" in stmt_kinds and "DELETE" in tokens:
            found.add("DELETE")
        if "OVERWRITE" in _nd_statement_violations(stmt_kinds, tokens):
            found.add("OVERWRITE")
    return found


def is_destructive(text: str) -> bool:
    return bool(destructive_kinds(text))


__all__ = [
    "CONTROL_KINDS",
    "DESTRUCTIVE_KINDS",
    "KINDS",
    "ND_ALLOWED_KINDS",
    "READ_ONLY_KINDS",
    "SIDE_EFFECT_FUNCTIONS",
    "classify_sql",
    "destructive_kinds",
    "is_destructive",
    "is_read_only",
    "nd_allowed",
    "nd_violations",
    "refused_kinds",
    "ro_allowed",
    "statement_count",
]
