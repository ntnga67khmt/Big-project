"""NV9.2 - Trich xuat MySQL dump TAWOS 1.1 theo tung dong.
Dat file trong scripts/ va chay tu thu muc goc:
    python scripts/tawos_extract.py

Khong can MySQL, khong thuc thi SQL, khong doc toan bo file vao RAM.
Nguon: https://github.com/SOLAR-group/TAWOS
Dataset: https://doi.org/10.5522/04/21308124
Chi luu cot can dung, bo noi dung mo ta va binh luan.
"""
import argparse
import csv
import math
import re
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "tawos" / "TAWOS.sql"
OUTPUT = ROOT / "data" / "processed" / "tawos"
REPORT = ROOT / "report"
# Bounded memory: standard mysqldump extended INSERT statements are usually
# much shorter than this limit. Stop explicitly if a nonstandard dump exceeds it.
MAX_STATEMENT = 128 * 1024 * 1024
PROGRESS = 256 * 1024 * 1024
TABLE_NAMES = {"issue": "Issue", "change_log": "Change_Log", "project": "Project"}
ISSUE_FIELDS = [
    "ID", "Issue_Key", "Project_ID", "Type", "Priority", "Status", "Resolution",
    "Creation_Date", "Estimation_Date", "Resolution_Date", "Last_Updated",
    "Story_Point", "Resolution_Time_Minutes", "Description_Changed_After_Estimation",
    "Story_Point_Changed_After_Estimation", "Reporter_ID", "Creator_ID",
]
ISSUE_COLUMNS = ISSUE_FIELDS + ["Description_Length"]
PROJECT_FIELDS = ["ID", "Project_Key", "Name"]
CHANGE_FIELDS = [
    "ID", "Issue_ID", "Field", "Change_Type", "Creation_Date",
    "From_Value", "To_Value", "From_String", "To_String",
]
CHANGE_COLUMNS = ["ID", "Issue_ID", "Creation_Date", "Kind", "Field",
                  "Old_Value", "New_Value", "Old_Description_Length",
                  "New_Description_Length"]
NEEDED = {
    "issue": ISSUE_FIELDS + ["Description"],
    "project": PROJECT_FIELDS,
    "change_log": CHANGE_FIELDS,
}
FILES = {
    "issue": ("issues.csv", ISSUE_COLUMNS),
    "project": ("projects.csv", PROJECT_FIELDS),
    "change_log": ("changes.csv", CHANGE_COLUMNS),
}

IDENT = rb"`([^`]+)`"
CREATE = re.compile(rb"^\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
                    rb"(?:`[^`]+`\.)?" + IDENT + rb"\s*\(", re.I)
COLUMN = re.compile(rb"^\s*`([^`]+)`\s+")
INSERT = re.compile(rb"^\s*INSERT\s+(?:IGNORE\s+)?INTO\s+"
                    rb"(?:`[^`]+`\.)?" + IDENT +
                    rb"\s*(?:\(([^)]*)\)\s*)?VALUES\s*", re.I)
MARK = re.compile(rb"[\\']")
END_VALUE = re.compile(rb"[,)]")
ESC = re.compile(rb"\\(.)|''", re.S)
NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?$")
ESCAPES = {b"0": b"\x00", b"b": b"\b", b"n": b"\n", b"r": b"\r",
           b"t": b"\t", b"Z": b"\x1a", b"\\": b"\\", b"'": b"'", b'"': b'"'}


def skip_ws(buf, pos):
    while pos < len(buf) and buf[pos] in b" \r\n\t":
        pos += 1
    return pos


def parse_rows(buf, start):
    """Parse extended INSERT VALUES, including escaped quotes and commas.
    Return one row of raw byte tokens at a time; do not execute SQL.
    """
    p, n = start, len(buf)
    while True:
        p = skip_ws(buf, p)
        if p >= n or buf[p] != 40:
            raise ValueError("Expected '(' at VALUES offset " + str(p))
        p += 1
        row = []
        while True:
            p = skip_ws(buf, p)
            if p >= n:
                raise ValueError("Incomplete SQL row")
            begin = p
            if buf[p] == 39:  # single-quoted MySQL string
                p += 1
                while True:
                    m = MARK.search(buf, p)
                    if m is None:
                        raise ValueError("Unterminated SQL string")
                    q = m.start()
                    if buf[q] == 92:  # backslash escape
                        p = q + 2
                    elif q + 1 < n and buf[q + 1] == 39:  # doubled quote
                        p = q + 2
                    else:
                        p = q + 1
                        break
                token = buf[begin:p]
            else:
                m = END_VALUE.search(buf, p)
                if m is None:
                    raise ValueError("Unterminated SQL value")
                p = m.start()
                token = buf[begin:p].strip()
                if not token:
                    raise ValueError("Empty unquoted SQL value")
            row.append(token)
            p = skip_ws(buf, p)
            if p >= n:
                raise ValueError("Incomplete SQL tuple")
            delim = buf[p]
            p += 1
            if delim == 41:
                break
            if delim != 44:
                raise ValueError("Expected ',' or ')' at offset " + str(p-1))
        yield row
        p = skip_ws(buf, p)
        if p >= n:
            raise ValueError("Missing SQL statement terminator")
        if buf[p] == 59:
            if buf[p+1:].strip():
                raise ValueError("Unexpected text after SQL statement")
            return
        if buf[p] != 44:
            raise ValueError("Expected ',' between SQL tuples")
        p += 1


def decode(token):
    """MySQL NULL is distinct from quoted 'NULL'. Unescape UTF-8 strings."""
    if token.upper() == b"NULL":
        return None
    if token.startswith(b"'"):
        # MySQL unknown escapes lose the backslash, except wildcard escapes.
        def replace(m):
            c = m.group(1)
            if c is None:
                return b"'"
            if c in (b"%", b"_"):
                return b"\\" + c
            return ESCAPES.get(c, c)
        token = ESC.sub(replace, token[1:-1])
    elif token.startswith((b"`", b'"', b"_binary")):
        raise ValueError("Unsupported token type in selected column")
    return token.decode("utf-8")


def length(token):
    value = decode(token)
    return None if value is None else len(value)


def finite_number(value, positive=False):
    if value is None or not NUMBER.fullmatch(value.strip()):
        return False
    num = float(value)
    return math.isfinite(num) and (num > 0 if positive else num >= 0)


def change_kind(field, kind):
    f = re.sub(r"[^a-z0-9]", "", (field or "").lower())
    c = (kind or "").upper().replace(" ", "_")
    if f == "status" or c == "STATUS":
        return "status"
    if f in {"issuetype", "type"}:
        return "type"
    if f == "priority":
        return "priority"
    if f in {"storypoint", "storypoints", "storypointestimate"} or c == "STORY_POINT":
        return "story_point"
    if f == "description":
        return "description"
    if f == "reporter":
        return "reporter"
    if f == "resolution":
        return "resolution"
    return None


def first_value(tokens, number=False):
    # Prefer human-readable string. Numeric SP may instead be stored in Value.
    for token in tokens:
        value = decode(token)
        if value is None:
            continue
        if number:
            if finite_number(value):
                return value
        else:
            # Status/priority/type/resolution are short labels, not raw text.
            if value.strip() and len(value) <= 256:
                return value
    return None


def description_change_length(primary, fallback):
    # From_String/To_String can be unavailable. From_Value/To_Value
    # may carry text. Keep only length; unknown remains missing, not zero.
    value = length(primary)
    return length(fallback) if value is None else value


def selected_row(table, get, counts):
    if table == "project":
        return [decode(get(f)) for f in PROJECT_FIELDS]
    if table == "issue":
        vals = [decode(get(f)) for f in ISSUE_FIELDS]
        scalars = dict(zip(ISSUE_FIELDS, vals))
        if finite_number(scalars["Story_Point"], positive=True):
            counts["issues_positive_story_point"] += 1
        if finite_number(scalars["Resolution_Time_Minutes"], positive=True):
            counts["issues_positive_resolution_time"] += 1
        if scalars["Resolution_Date"] and scalars["Resolution"]:
            counts["issues_with_resolution_date_and_status"] += 1
        if (finite_number(scalars["Story_Point"], positive=True) and
                finite_number(scalars["Resolution_Time_Minutes"], positive=True)):
            counts["issues_positive_sp_and_time"] += 1
        return vals + [length(get("Description"))]
    field = decode(get("Field"))
    kind = change_kind(field, decode(get("Change_Type")))
    if kind is None:
        return None
    counts["changes_" + kind] += 1
    old = new = old_len = new_len = None
    if kind == "description":
        old_len = description_change_length(get("From_String"), get("From_Value"))
        new_len = description_change_length(get("To_String"), get("To_Value"))
    elif kind != "reporter":
        # Do not retain reporter names or other personal identifiers.
        old = first_value([get("From_String"), get("From_Value")], kind == "story_point")
        new = first_value([get("To_String"), get("To_Value")], kind == "story_point")
    return [decode(get("ID")), decode(get("Issue_ID")), decode(get("Creation_Date")),
            kind, field, old, new, old_len, new_len]


def validate_columns(table, cols):
    lower = [c.lower() for c in cols]
    if len(lower) != len(set(lower)):
        raise ValueError(f"Duplicate columns in {table}")
    missing = [f for f in NEEDED[table] if f.lower() not in lower]
    if missing:
        raise ValueError(f"Schema {table} missing columns: {missing}")
    return {f: lower.index(f.lower()) for f in NEEDED[table]}


def extract(source, output, report):
    source = Path(source)
    output = Path(output)
    report = Path(report)
    if not source.is_file():
        raise FileNotFoundError("Missing source: " + str(source))
    output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    size = source.stat().st_size
    schemas = {}
    ddl = None
    read_bytes = 0
    next_progress = PROGRESS
    counts = Counter()
    written = Counter()
    rows_read = Counter()
    targets = {table: output / file for table, (file, cols) in FILES.items()}
    audit_path = report / "tawos_extract_audit.csv"
    schema_path = report / "tawos_extract_schema.csv"
    all_targets = list(targets.values()) + [audit_path, schema_path]
    parts = {p: p.with_suffix(p.suffix + ".part") for p in all_targets}
    print(f"Source: {source.name} ({size/1e9:.2f} GB)", flush=True)
    print("Reading dump. No SQL server required.", flush=True)
    try:
        with ExitStack() as stack:
            writers = {}
            f = stack.enter_context(source.open("rb", buffering=4*1024*1024))
            for table, (_, columns) in FILES.items():
                handle = stack.enter_context(parts[targets[table]].open(
                    "w", encoding="utf-8-sig", newline=""))
                writers[table] = csv.writer(handle)
                writers[table].writerow(columns)
            while True:
                line = f.readline(MAX_STATEMENT+1)
                if not line:
                    break
                read_bytes += len(line)
                if len(line) > MAX_STATEMENT:
                    raise ValueError("SQL line exceeds 128 MiB limit")
                if read_bytes >= next_progress:
                    print(f"{read_bytes/size:.1%} | Issue={rows_read['issue']:,} | "
                          f"changes={rows_read['change_log']:,}", flush=True)
                    next_progress = read_bytes + PROGRESS
                # DDL order is read from actual dump, never assumed from memory.
                if ddl is not None:
                    m = COLUMN.match(line)
                    if m:
                        schemas[ddl].append(m.group(1).decode("utf-8"))
                    if line.lstrip().startswith(b")"):
                        validate_columns(ddl, schemas[ddl])
                        print(f"Schema {TABLE_NAMES[ddl]}: {len(schemas[ddl])} columns", flush=True)
                        ddl = None
                    continue
                m = CREATE.match(line)
                if m:
                    table = m.group(1).decode("utf-8").lower()
                    if table in NEEDED:
                        ddl = table
                        schemas[table] = []
                    continue
                m = INSERT.match(line)
                if not m:
                    continue
                table = m.group(1).decode("utf-8").lower()
                if table not in NEEDED:
                    continue
                prefix_end = m.end()
                explicit = m.group(2)
                if explicit is not None:
                    cols = [x.strip().strip(b"`").decode("utf-8") for x in explicit.split(b",")]
                elif table in schemas:
                    cols = schemas[table]
                else:
                    raise ValueError("No CREATE TABLE or column list for " + table)
                idx = validate_columns(table, cols)
                if not line.rstrip().endswith(b";"):
                    statement = bytearray(line)
                    while not statement.rstrip().endswith(b";"):
                        extra = f.readline(MAX_STATEMENT+1)
                        if not extra:
                            raise ValueError("Incomplete SQL INSERT for " + table)
                        read_bytes += len(extra)
                        statement.extend(extra)
                        if len(statement) > MAX_STATEMENT:
                            raise ValueError("SQL statement exceeds 128 MiB limit")
                    line = bytes(statement)
                for raw in parse_rows(line, prefix_end):
                    rows_read[table] += 1
                    if len(raw) != len(cols):
                        raise ValueError(f"{table} row {rows_read[table]} has {len(raw)} "
                                         f"values, schema has {len(cols)}")
                    get = lambda col: raw[idx[col]]
                    vals = selected_row(table, get, counts)
                    if vals is not None:
                        writers[table].writerow(vals)
                        written[table] += 1
            if ddl is not None:
                raise ValueError("Incomplete CREATE TABLE")
        for table in NEEDED:
            if rows_read[table] == 0:
                raise ValueError("No rows found in " + TABLE_NAMES[table])
            if written[table] == 0:
                raise ValueError("No suitable rows exported for " + TABLE_NAMES[table])
        if read_bytes != size:
            raise ValueError("Source size changed during read")
        if written["issue"] != rows_read["issue"] or written["project"] != rows_read["project"]:
            raise AssertionError("Unexpected missing issue/project records")
        with parts[audit_path].open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["metric", "value"])
            writer.writerow(["source_bytes", size])
            for table in NEEDED:
                writer.writerow([table + "_rows_read", rows_read[table]])
                writer.writerow([table + "_rows_written", written[table]])
            for metric, value in sorted(counts.items()):
                writer.writerow([metric, value])
        with parts[schema_path].open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["table", "position", "column"])
            for table, columns in schemas.items():
                writer.writerows((TABLE_NAMES[table], pos, col)
                                 for pos, col in enumerate(columns, 1))
        # Publish only after all input and output checks succeed.
        for target in all_targets:
            parts[target].replace(target)
    except BaseException:
        for part in parts.values():
            part.unlink(missing_ok=True)
        raise
    print("\n========== TAWOS EXTRACT ==========", flush=True)
    for table in NEEDED:
        print(f"{TABLE_NAMES[table]}: read={rows_read[table]:,} | written={written[table]:,}")
    for name in ("issues_positive_story_point", "issues_positive_resolution_time",
                 "issues_positive_sp_and_time"):
        print(f"{name}: {counts[name]:,}")
    print(f"Change types: {', '.join(k.removeprefix('changes_') for k in counts if k.startswith('changes_'))}")
    print("Output: data/processed/tawos")
    print("Audit: report/tawos_extract_audit.csv")
    print("Da hoan thanh trich xuat TAWOS (NV9)!", flush=True)
    return rows_read, written, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    try:
        extract(args.source, OUTPUT, REPORT)
    except KeyboardInterrupt:
        print("\nDa dung. Chay lai lenh de trich xuat lai.")
        return 130
    except (ValueError, OSError, UnicodeError) as exc:
        print(f"LOI: {exc}", file=sys.stderr)
        print("Khong gui du lieu SQL lon. Gui anh loi CMD de kiem tra.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
