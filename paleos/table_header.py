"""
Commented header of a PALEOS table, written with the same layout by every table generator.

Lines are at most 79 characters and start with '#'. The title and the closing line are ruled with '=', each section opens with a '-' rule and its heading, and text is wrapped with a hanging indent.
"""

import re
import textwrap

WIDTH = 79
RULE = '# ' + '=' * (WIDTH - 2)
SECTION_RULE = '# ' + '-' * (WIDTH - 2)


GLUE = '\u00a0'
UNITS = r'(?=(K|GPa|TPa|MPa|kPa|Pa|bar|kJ/mol|J/|g/cm|kB|points)\b)'


def _wrap(text, first, rest):
    # Text between backticks, and a number with its unit, stay on one line
    text = re.sub(r'`([^`]*)`', lambda m: m.group(1).replace(' ', GLUE), text)
    text = re.sub(r'(\d) ' + UNITS, r'\1' + GLUE, text)
    lines = textwrap.wrap(text, WIDTH, initial_indent=first, subsequent_indent=rest,
                          break_long_words=False, break_on_hyphens=False)
    return [line.replace(GLUE, ' ') for line in lines] or [first.rstrip()]


def _rows(pairs, indent):
    width = max(len(key) for key, _ in pairs)
    lines = []
    for key, text in pairs:
        first = f"{indent}{key:<{width}} : "
        lines += _wrap(text, first, '#' + ' ' * (len(first) - 1))
    return lines


def format_header(title, top, sections):
    """
    Return the header as one string ending with a newline.

    title is the first line, top is a list of (label, text) rows set under the title (release, reference, code), and sections is a list of (heading, entries). An entry is a str for a wrapped paragraph, ('-', text) for a bullet, ('code', line) for a line kept as written, or (key, text) for a row whose text lines up after the widest key of its section. In text, a span between backticks is never broken across lines and loses its backticks.
    """
    lines = [RULE, f"# {title}", RULE] + _rows(top, '# ')
    for heading, entries in sections:
        lines += [SECTION_RULE, f"# {heading}"]
        rows = []
        for entry in entries + [None]:
            if isinstance(entry, tuple) and entry[0] not in ('-', 'code'):
                rows.append(entry)
                continue
            if rows:
                lines += _rows(rows, '#   ')
                rows = []
            if entry is None:
                continue
            if isinstance(entry, str):
                lines += _wrap(entry, '#   ', '#   ')
            elif entry[0] == '-':
                lines += _wrap(entry[1], '#   - ', '#     ')
            else:
                lines.append(f"#   {entry[1]}".rstrip())
    lines.append(RULE)
    return '\n'.join(lines) + '\n'
