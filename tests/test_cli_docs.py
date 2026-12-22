# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check the hand-written ``docs/cli.md`` against the real click commands.

The page is split into sections by its headings: a heading that names a
command in backticks (``## `discover` ``, ``### `dowhy effect` ``)
starts that command's section, a ``###``
heading without one continues the section above it, and a ``##`` heading
without one ends it. The text before the first ``##`` heading documents the
global options. The tests then check that:

* every command and subcommand (including the ``dowhy`` group) has a section;
* every option of a command is listed by each of its long names in an option
  table of its section, and every option a table lists exists;
* in a section naming several commands, each table is scoped by the line
  before it ("Options of both commands:", "Options of `<command>` only:") and lists
  exactly the options of the commands in its scope;
* a choice list written in a table (``--refine [gates\\|shrink]``)
  matches the option's ``click.Choice``;
* a table's Default cell names the option's fixed click default (defaults
  computed at run time, flags and required options are not checked; the
  Description column is free text and not checked);
* every ``causal-ts ...`` line, in code blocks and inline code, names real
  commands and options, and each runnable example has the command's arguments;
* every leaf command's section has at least one runnable example (no
  ``[OPTIONS]`` or ``GRAPH``-style placeholders);
* every other ``--option`` the page mentions exists on some command.
"""

import re
import shlex
import warnings
from pathlib import Path

import click
import pytest

from causalts.cli import main

DOC = Path(__file__).resolve().parents[1] / "docs" / "cli.md"
PROG = "causal-ts"
# Options click adds to every command.
BUILTIN = {"--help", "-h"}
# Removed options the docs name in their migration note (hidden, kept only to
# raise an error that points to the replacement).
REMOVED = {"--lag-list"}

_OPT_RE = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")
_CODE_RE = re.compile(r"`([^`]+)`")
_HEADING_RE = re.compile(r"^(#{2,3})\s+(.*)$")
# A positional argument written as a placeholder: GRAPH, DATA.csv, GRAPH_TRUE.npy.
_PLACEHOLDER_RE = re.compile(r"^[A-Z][A-Z_]*(\.[a-z]+)?$")
_SHELL_STOP = {"|", "||", "&&", ";", ">", ">>", "<"}


def _walk(cmd, path=()):
    yield path, cmd
    if isinstance(cmd, click.Group):
        for name, sub in sorted(cmd.commands.items()):
            if not sub.hidden:
                yield from _walk(sub, path + (name,))


COMMANDS = dict(_walk(main))


def _options(cmd):
    return [p for p in cmd.params if isinstance(p, click.Option) and not p.hidden]


def _names(opt):
    return list(opt.opts) + list(opt.secondary_opts)


def _long_names(cmd):
    return {n for o in _options(cmd) for n in _names(o) if n.startswith("--")}


def _lookup(cmd, token):
    for opt in _options(cmd):
        if token in _names(opt):
            return opt
    return None


def _label(path):
    return " ".join((PROG,) + path)


# ---------------------------------------------------------------------------
# Parsing the page
# ---------------------------------------------------------------------------
class Section:
    def __init__(self, paths, heading):
        self.paths = paths
        self.heading = heading
        self.lines = []

    @property
    def text(self):
        return "\n".join(self.lines)

    def table_first_cells(self):
        """The first cell of every table row (header and rule rows dropped)."""
        cells = []
        for line in self.lines:
            if not line.startswith("|"):
                continue
            cell = re.split(r"(?<!\\)\|", line)[1].strip()
            if not cell or set(cell) <= set("-: "):
                continue
            cells.append(cell)
        return cells

    def scoped_tables(self):
        """Each table as ``(scope, first cells)``. In a section naming several
        commands, the line before a table scopes it: "Options of `irf` only:"
        to that command, "Options of both commands:" (or "all commands") to
        every command of the section. ``scope`` is None without such a line."""
        tables = []
        lead, in_table = None, False
        for line in self.lines:
            if line.startswith("|"):
                if not in_table:
                    tables.append((_table_scope(lead, self.paths), []))
                    in_table = True
                cell = re.split(r"(?<!\\)\|", line)[1].strip()
                if cell and not set(cell) <= set("-: "):
                    tables[-1][1].append(cell)
                continue
            in_table = False
            if line.strip():
                lead = line.strip()
        return tables


def _table_scope(lead, paths):
    """The command paths a table's lead-in line scopes it to, or None."""
    if lead is None:
        return None
    if re.match(r"Options of (both|all) commands\b", lead):
        return list(paths)
    m = re.match(r"Options of `([^`]+)` only\b", lead)
    if m:
        words = tuple(m.group(1).split())
        if words and words[0] == PROG:
            words = words[1:]
        return [words]
    return None


def _heading_commands(title):
    """The command paths a heading names, or None if it names none."""
    paths = []
    for span in _CODE_RE.findall(title):
        words = tuple(span.split())
        if words and words[0] == PROG:
            words = words[1:]
        paths.append(words)
    return paths or None


def _parse_doc(text):
    """Split the page into sections; return (sections, code blocks, prose)."""
    sections = [Section([()], "(global options)")]
    current = sections[0]
    code_blocks = []  # (section, [lines]) of every ``bash`` block
    prose = []  # (section, line) outside code blocks
    in_code = None
    for line in text.splitlines():
        if in_code is not None:
            if line.startswith("```"):
                if in_code[0]:
                    code_blocks.append((current, in_code[1]))
                in_code = None
            else:
                in_code[1].append(line)
            if current is not None:
                current.lines.append(line)
            continue
        if line.startswith("```"):
            in_code = (line.strip() in ("```bash", "```sh", "```console"), [])
            if current is not None:
                current.lines.append(line)
            continue
        m = _HEADING_RE.match(line)
        if m:
            level, title = len(m.group(1)), m.group(2)
            paths = _heading_commands(title)
            if paths is not None:
                current = Section(paths, title)
                sections.append(current)
                continue
            if level == 2:
                current = None
                continue
        if current is not None:
            current.lines.append(line)
        prose.append((current, line))
    return sections, code_blocks, prose


DOC_TEXT = DOC.read_text(encoding="utf-8")
SECTIONS, CODE_BLOCKS, PROSE = _parse_doc(DOC_TEXT)


def _sections_for(path):
    return [s for s in SECTIONS if path in s.paths]


# ---------------------------------------------------------------------------
# Parsing ``causal-ts ...`` command lines
# ---------------------------------------------------------------------------
def _command_lines(lines):
    """Join ``\\`` continuations and yield each line that runs ``causal-ts``."""
    joined, buf = [], ""
    for line in lines:
        if line.rstrip().endswith("\\"):
            buf += line.rstrip()[:-1] + " "
            continue
        joined.append(buf + line)
        buf = ""
    if buf:
        joined.append(buf)
    for line in joined:
        if line.strip().startswith(PROG + " ") or line.strip() == PROG:
            yield line.strip()


def _tokens(line):
    lex = shlex.shlex(line, posix=True, punctuation_chars="|&;<>")
    lex.whitespace_split = True
    lex.commenters = "#"
    out = []
    for tok in lex:
        if tok in _SHELL_STOP:
            break
        out.append(tok)
    return out


def _check_line(line, strict):
    """Check one ``causal-ts`` line; return (command path, errors, runnable).

    ``strict`` lines are parsed fully: unknown options, wrong argument counts
    and placeholders are reported (and placeholders make the line not
    runnable). Lenient lines (synopses with ``[OPTIONS]``, inline code) only
    have their command and option names checked.
    """
    errors = []
    tokens = _tokens(line)[1:] if strict else line.split()[1:]
    path, cmd = (), main
    positionals = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        i += 1
        if not strict:
            tok = tok.strip("[]")
            for name in _OPT_RE.findall(tok):
                if name not in _long_names(cmd) | BUILTIN:
                    errors.append(f"{_label(path)} has no option {name}")
            if (
                isinstance(cmd, click.Group)
                and not tok.startswith("-")
                and tok in cmd.commands
            ):
                path, cmd = path + (tok,), cmd.commands[tok]
            continue
        if tok.startswith("-") and len(tok) > 1 and not _is_number(tok):
            name, _, inline = tok.partition("=")
            if name in BUILTIN:
                continue
            if re.fullmatch(r"-[a-zA-Z]{2,}", name):  # -vv
                if all(_lookup(cmd, "-" + c) for c in name[1:]):
                    continue
            opt = _lookup(cmd, name)
            if opt is None:
                errors.append(f"{_label(path)} has no option {name}")
                continue
            if opt.is_flag or opt.count:
                continue
            value = inline or (tokens[i] if i < len(tokens) else None)
            if not inline:
                i += opt.nargs
            error = _choice_error(opt, value)
            if error:
                errors.append(f"{line!r}: {error} for {_label(path)} {name}")
            continue
        if isinstance(cmd, click.Group):
            if tok not in cmd.commands:
                errors.append(f"{_label(path)} has no command {tok!r}")
                return path, errors, False
            path, cmd = path + (tok,), cmd.commands[tok]
            continue
        positionals.append(tok)
    runnable = strict and not isinstance(cmd, click.Group)
    if strict and not isinstance(cmd, click.Group):
        low, high = _argument_bounds(cmd)
        if not low <= len(positionals) <= high:
            want = f"{low}+" if high == float("inf") else f"{low}-{high}"
            if low == high:
                want = str(low)
            errors.append(
                f"{line!r}: {_label(path)} takes {want} argument(s), "
                f"got {positionals}"
            )
        if any(_PLACEHOLDER_RE.match(p) for p in positionals):
            runnable = False
    return path, errors, runnable


def _argument_bounds(cmd):
    """The fewest and most positional values ``cmd`` accepts: optional
    arguments add only to the maximum, ``nargs=-1`` makes it unbounded (and
    adds one to the minimum only when required)."""
    low, high = 0, 0
    for arg in cmd.params:
        if not isinstance(arg, click.Argument):
            continue
        if arg.nargs == -1:
            high = float("inf")
            low += 1 if arg.required else 0
        else:
            high += arg.nargs
            low += arg.nargs if arg.required else 0
    return low, high


def _choice_error(opt, value):
    """Why ``value`` is not a valid choice of ``opt`` (None if it is, if the
    option is not a ``click.Choice`` or if the value is a placeholder). The
    option's own type converts it, so ``_NameChoice``'s former names pass."""
    if (
        value is None
        or opt.nargs != 1
        or not isinstance(opt.type, click.Choice)
        or _PLACEHOLDER_RE.match(value)
    ):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # former names warn
            opt.type.convert(value, opt, None)
    except click.BadParameter:
        return f"{value!r} is not a valid choice"
    return None


def _is_number(tok):
    try:
        float(tok)
    except ValueError:
        return False
    return True


def _all_command_lines():
    """Yield (section, line, strict) for every ``causal-ts`` line on the page."""
    for section, lines in CODE_BLOCKS:
        for line in _command_lines(lines):
            yield section, line, "[" not in line and "..." not in line
    for section, line in PROSE:
        for span in _CODE_RE.findall(line):
            if span.startswith(PROG + " "):
                yield section, span, False


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_walk_finds_the_dowhy_group():
    """Guard the walk itself: the nested group and its subcommands are seen."""
    assert ("dowhy",) in COMMANDS
    assert ("dowhy", "effect") in COMMANDS
    assert ("discover",) in COMMANDS


@pytest.mark.parametrize("path", sorted(COMMANDS), ids=_label)
def test_every_command_has_a_section(path):
    assert _sections_for(path), f"docs/cli.md has no section for `{_label(path)}`"


def test_every_section_names_a_real_command():
    for section in SECTIONS:
        for path in section.paths:
            assert path in COMMANDS, (
                f"docs/cli.md heading {section.heading!r} names "
                f"`{_label(path)}`, which is not a command"
            )


@pytest.mark.parametrize("path", sorted(COMMANDS), ids=_label)
def test_every_option_is_in_its_table(path):
    """Each option's main long name and its ``--no-...`` form head a table
    row; legacy aliases (``--lag-sel-algo``) may be named anywhere in a row."""
    cmd = COMMANDS[path]
    listed, in_rows = set(), set()
    for section in _sections_for(path):
        for cell in section.table_first_cells():
            listed.update(_OPT_RE.findall(cell))
        for line in section.lines:
            if line.startswith("|"):
                in_rows.update(_OPT_RE.findall(line))
    missing = []
    for opt in _options(cmd):
        longs = [n for n in opt.opts if n.startswith("--")]
        heads = longs[:1] + [n for n in opt.secondary_opts if n.startswith("--")]
        missing += [n for n in heads if n not in listed]
        missing += [n for n in longs[1:] if n not in in_rows]
    missing = sorted(missing)
    assert not missing, (
        f"the option table of `{_label(path)}` in docs/cli.md does not list "
        f"{missing}"
    )


def _section_paths_with_subcommands(section):
    """The section's known command paths; a (non-root) group also brings its
    subcommands, whose shared options the group's section may table."""
    paths = []
    for p in section.paths:
        if p not in COMMANDS:
            continue  # reported by test_every_section_names_a_real_command
        paths.append(p)
        if p and isinstance(COMMANDS[p], click.Group):
            paths += [s for s in COMMANDS if s[: len(p)] == p and s != p]
    return paths


def test_every_tabled_option_exists():
    """A section's tables list only its commands' options; a group's section
    may also list options its subcommands share (``dowhy``'s ``--data``)."""
    errors = []
    for section in SECTIONS:
        known = set(BUILTIN)
        for p in _section_paths_with_subcommands(section):
            known |= _long_names(COMMANDS[p])
        for cell in section.table_first_cells():
            for name in _OPT_RE.findall(cell):
                if name not in known:
                    errors.append(f"{section.heading}: {name}")
    assert not errors, f"docs/cli.md tables list options that do not exist: {errors}"


def _placement_errors(section):
    """In a section naming several commands, each table lists exactly the
    options that the commands in its scope, and no others there, have."""
    paths = [p for p in section.paths if p in COMMANDS]
    if len(paths) < 2:
        return []
    errors = []
    for scope, cells in section.scoped_tables():
        if scope is None:
            errors.append(
                f"{section.heading}: a table without an 'Options of `X` only:' "
                "or 'Options of both commands:' line before it"
            )
            continue
        where = "both commands" if len(scope) > 1 else f"`{' '.join(scope[0])}` only"
        for cell in cells:
            for name in _OPT_RE.findall(cell):
                if name in BUILTIN:
                    continue
                has = [p for p in paths if name in _long_names(COMMANDS[p])]
                if sorted(has) != sorted(scope):
                    on = " and ".join(f"`{_label(p)}`" for p in has) or "no command"
                    errors.append(
                        f"{section.heading}: {name} is in the table of {where}, "
                        f"but only {on} has it"
                    )
    return errors


def test_options_are_in_the_right_commands_table():
    """A section documenting several commands splits its options into tables of
    all of them and of each one only; each option must sit in the right one."""
    errors = [e for s in SECTIONS for e in _placement_errors(s)]
    assert not errors, "\n".join(errors)


def test_tabled_choices_match_click():
    """``--opt [a\\|b]`` in a table must list exactly the click choices; a
    group's shared table is checked against each subcommand with the option."""
    errors = []
    pattern = re.compile(r"(--[a-z][a-z0-9-]*) \[([^\]]+)\]")
    for section in SECTIONS:
        for cell in section.table_first_cells():
            for name, listed in pattern.findall(cell):
                for path in _section_paths_with_subcommands(section):
                    opt = _lookup(COMMANDS[path], name)
                    if opt is None or not isinstance(opt.type, click.Choice):
                        continue
                    documented = {c.strip() for c in re.split(r"\\?\|", listed)}
                    actual = {str(c) for c in opt.type.choices}
                    if documented != actual:
                        errors.append(
                            f"`{_label(path)} {name}`: docs list "
                            f"{sorted(documented)}, click has {sorted(actual)}"
                        )
    assert not errors, "\n".join(errors)


def _table_rows(section):
    """Every table row of the section as a list of stripped cells."""
    rows = []
    for line in section.lines:
        if line.startswith("|"):
            rows.append([c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]])
    return rows


def _static_default(opt):
    """The option's fixed default value, or None if it has none worth checking
    (required, unset, computed by a callable, a flag, a counter or multiple)."""
    d = opt.default
    if (
        opt.required
        or opt.is_flag
        or opt.count
        or opt.multiple
        or d is None
        or callable(d)
        or isinstance(d, bool)
        or not isinstance(d, (str, int, float))
    ):
        return None
    return d


def _default_spellings(d):
    """Ways the page may write a default: ``0.0`` may appear as ``0``."""
    forms = {str(d)}
    if isinstance(d, float):
        forms.add(f"{d:g}")
        if d.is_integer():
            forms.add(str(int(d)))
    return forms


def _cell_tokens(cell):
    return set(_CODE_RE.findall(cell)) | set(re.findall(r"[\w.+:-]+", cell))


def _split_top_level(cell):
    """Split a cell on commas outside backticks, parentheses and brackets."""
    parts, depth, in_code, buf = [], 0, False, ""
    for ch in cell:
        if ch == "`":
            in_code = not in_code
        elif not in_code and ch in "([":
            depth += 1
        elif not in_code and ch in ")]":
            depth -= 1
        elif ch == "," and not in_code and depth == 0:
            parts.append(buf.strip())
            buf = ""
            continue
        buf += ch
    parts.append(buf.strip())
    return parts


def _own_default_slot(row, name):
    """The part of the Default cell that belongs to option ``name``.

    A row naming several options (``--control-value FLOAT``,
    ``--treatment-value FLOAT`` | ``0``, ``1``) gives each option the
    Default slot at its own position, so swapped or changed defaults are
    caught. When the counts differ (a single default written with commas)
    the whole cell is used.
    """
    heads = _split_top_level(row[0])
    slots = _split_top_level(row[1])
    if len(heads) > 1 and len(heads) == len(slots):
        for head, slot in zip(heads, slots):
            if name in _OPT_RE.findall(head):
                return slot
    return row[1]


def _defaults_errors(path):
    """Rows heading an option of ``path`` whose Default cell, when filled in,
    does not name the option's click default. A row with an empty Default
    cell (``--data, --mechanism | | As above``) points at another row; at
    least one row must name the default."""
    errors = []
    sections = []
    for s in SECTIONS:
        if path in _section_paths_with_subcommands(s):
            sections.append(s)
    for opt in _options(COMMANDS[path]):
        d = _static_default(opt)
        if d is None:
            continue
        name = next(n for n in opt.opts if n.startswith("--"))
        cells = [
            _own_default_slot(row, name)
            for s in sections
            for row in _table_rows(s)
            if len(row) > 1 and name in _OPT_RE.findall(row[0]) and row[1]
        ]
        forms = _default_spellings(d)
        if not cells or not any(forms & _cell_tokens(c) for c in cells):
            errors.append(
                f"`{_label(path)} {name}`: default {d!r}, docs say {cells or 'nothing'}"
            )
    return errors


@pytest.mark.parametrize("path", sorted(COMMANDS), ids=_label)
def test_tabled_defaults_match_click(path):
    """The Default column names each option's fixed click default."""
    errors = _defaults_errors(path)
    assert not errors, "\n".join(errors)


def test_command_lines_use_real_commands_and_options():
    errors = []
    for _, line, strict in _all_command_lines():
        _, line_errors, _ = _check_line(line, strict)
        errors.extend(line_errors)
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize(
    "path",
    sorted(p for p, c in COMMANDS.items() if p and not isinstance(c, click.Group)),
    ids=_label,
)
def test_every_command_section_has_a_runnable_example(path):
    for section, line, strict in _all_command_lines():
        if section is None or path not in section.paths:
            continue
        got, errors, runnable = _check_line(line, strict)
        if got == path and runnable and not errors:
            return
    pytest.fail(
        f"the section of `{_label(path)}` in docs/cli.md has no runnable example "
        "(a ```bash line with real file names instead of placeholders)"
    )


def test_every_mentioned_option_exists():
    known = (
        set().union(*(_long_names(c) for c in COMMANDS.values())) | BUILTIN | REMOVED
    )
    unknown = sorted(set(_OPT_RE.findall(DOC_TEXT)) - known)
    assert not unknown, f"docs/cli.md mentions options no command has: {unknown}"


def test_parser_catches_drift():
    """The line checker reports unknown commands, options and arguments."""
    assert _check_line("causal-ts discover data.csv --max-lag 2", True) == (
        ("discover",),
        [],
        True,
    )
    _, errors, _ = _check_line("causal-ts discover data.csv --no-such-flag", True)
    assert errors
    _, errors, _ = _check_line("causal-ts no-such-command data.csv", True)
    assert errors
    _, errors, _ = _check_line("causal-ts dowhy effect --data d.csv", True)
    assert errors  # missing GRAPH argument
    _, errors, runnable = _check_line("causal-ts plot GRAPH", True)
    assert not errors and not runnable
    _, errors, _ = _check_line("causal-ts plot GRAPH [--no-such-flag]", False)
    assert errors
    # Choice values go through the option's own type.
    _, errors, _ = _check_line("causal-ts ci-test-info --test no-such-test", True)
    assert errors
    _, errors, _ = _check_line("causal-ts ci-test-info --test=no-such-test", True)
    assert errors
    _, errors, _ = _check_line("causal-ts ci-test-info --test gpdc", True)
    assert errors  # a tigramite-only test
    _, errors, _ = _check_line("causal-ts ci-test-info --test parcorr-gpu", True)
    assert not errors  # a former name
    _, errors, _ = _check_line("causal-ts ci-test-info --test TEST_NAME", True)
    assert not errors  # a placeholder


def test_argument_bounds_allow_optional_and_variadic_arguments():
    """Optional arguments and ``nargs=-1`` do not demand an exact count."""

    def command(*args):
        return click.Command("c", params=list(args))

    one = click.Argument(["a"])
    optional = click.Argument(["b"], required=False)
    variadic = click.Argument(["rest"], nargs=-1)
    required_variadic = click.Argument(["files"], nargs=-1, required=True)
    pair = click.Argument(["xy"], nargs=2)
    assert _argument_bounds(command()) == (0, 0)
    assert _argument_bounds(command(one)) == (1, 1)
    assert _argument_bounds(command(one, optional)) == (1, 2)
    assert _argument_bounds(command(one, variadic)) == (1, float("inf"))
    assert _argument_bounds(command(required_variadic)) == (1, float("inf"))
    assert _argument_bounds(command(pair)) == (2, 2)
