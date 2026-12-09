"""Parse Python and Markdown sources into retrievable chunks."""

from markdown_it import MarkdownIt
from markdown_it.token import Token
import ast
from typing import List, Tuple, Dict, Any


class Chunk:
    """Store one bounded source chunk and its retrieval metadata.

    Args:
        chunk_id: The chunk identifier.
        doc_id: The document identifier.
        content: The stored chunk content.
        start_index: The character offset where the chunk starts.
        end_index: The character offset where the chunk ends.
        context: Context used to improve retrieval.
        max_chars: The maximum number of characters allowed.
    """

    def __init__(
        self,
        chunk_id: int,
        doc_id: str,
        content: str,
        start_index: int,
        end_index: int,
        context: str = "",
        max_chars: int = 2000
    ) -> None:
        """Initialize a source chunk and validate its size."""
        if any((
            len(content) > max_chars,
            end_index - start_index - 1 > max_chars
        )):
            raise ValueError(f"chunk exceeds maximum size of {max_chars}")
        self.id = chunk_id
        self.document = doc_id
        self.content = content
        self.start_index = start_index
        self.end_index = end_index
        self.context = context

    def to_dict(self) -> Dict[str, Any]:
        """Return the serializable core metadata for this chunk."""
        return {
            "id": self.id,
            "file": self.document,
            "content": self.content,
            "start_index": self.start_index,
            "end_index": self.end_index
        }

    def dump(self, chunk_dict: Dict[int, Dict[str, Any]]) -> None:
        """Add this chunk's indexable metadata to a dictionary."""
        chunk_dict[self.id] = {
            "file": self.document,
            "context": self.context,
            "start_index": self.start_index,
            "end_index": self.end_index
        }


class Unit:
    """Represent a source segment and its contextual metadata."""

    def __init__(
        self,
        start_index: int,
        end_index: int,
        content: str,
        context: str = "",
        unit_type: str = ""
    ) -> None:
        """Initialize a source unit and its location metadata."""
        self.start_index = start_index
        self.end_index = end_index
        self.content = content
        self.context = context
        self.unit_type = unit_type


def build_line_offsets(source: str) -> List[int]:
    """Return character offsets at the start of each source line."""
    offsets = [0]

    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))

    return offsets


def split_oversized_unit(
    source: str,
    unit: Unit,
    max_chars: int = 2000
) -> List[Unit]:
    """Split oversized units using source line boundaries."""

    if len(unit.content) <= max_chars:
        return [unit]

    result: List[Unit] = []

    start = unit.start_index
    end = unit.end_index

    while start < end:

        limit = min(start + max_chars, end)

        if limit == end:
            split_at = end
        else:
            split_at = source.rfind("\n", start, limit)

            if split_at <= start or split_at - start < max_chars // 2:
                split_at = limit
            else:
                split_at += 1

        content = source[start:split_at]

        result.append(
            Unit(
                start,
                split_at,
                content,
                unit.context,
                unit.unit_type
            )
        )

        start = split_at

    return result


def get_python_units(source: str) -> List[Unit]:
    """Extract syntax-aware units from Python source code."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    lines = source.splitlines(keepends=True)
    line_offsets = build_line_offsets(source)

    units: List[Unit] = []

    def position_to_offset(lineno: int, byte_col: int) -> int:
        """Convert an AST position to a source character offset."""
        line = lines[lineno - 1]
        char_col = len(line.encode("utf-8")[:byte_col].decode("utf-8"))
        return line_offsets[lineno - 1] + char_col

    def get_position(node: ast.stmt) -> Tuple[int, int]:
        """Return character bounds for an AST statement."""

        if node.end_col_offset is None or node.end_lineno is None:
            raise TypeError(f"invalid type to get position: {node.__class__}")

        start_line = node.lineno
        end_line = node.end_lineno

        decorators = getattr(node, "decorator_list", [])

        if decorators:
            start_line = min(
                start_line, *(decorator.lineno for decorator in decorators)
            )

        start = position_to_offset(
            start_line,
            0 if start_line != node.lineno else node.col_offset
        )
        end = position_to_offset(end_line, node.end_col_offset)
        return start, end

    def add_unit(node: ast.stmt, context: str, unit_type: str) -> None:
        """Append an AST statement as a source unit."""
        start, end = get_position(node)

        if start >= end:
            return

        units.append(Unit(start, end, source[start:end], context, unit_type))

    def is_function(node: ast.stmt) -> bool:
        """Return whether a node is a synchronous or async function."""
        return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))

    def visit_function(
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        parents: List[str]
    ) -> None:
        """Add a function and recursively visit nested declarations."""
        name: str = node.name

        context_parts = parents + [f"Function: {name}"]
        context = " > ".join(context_parts)

        # index the complete function
        add_unit(node, context, "function")

        # nested functions and classes
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit_function(child, context_parts)
            elif isinstance(child, ast.ClassDef):
                visit_class(child, context_parts)

    def visit_class(node: ast.ClassDef, parents: List[str]) -> None:
        """Add a class and recursively visit its direct members."""
        context_parts = parents + [f"Class: {node.name}"]
        context = " > ".join(context_parts)

        # preserve class declaration; no method duplication
        if node.body:
            first_start, _ = get_position(node.body[0])
            class_start, _ = get_position(node)

            if class_start < first_start:
                units.append(Unit(
                    class_start,
                    first_start,
                    source[class_start:first_start],
                    context,
                    "class_header"
                ))
        else:
            add_unit(node, context, "class")

        # visit direct class members
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit_function(child, context_parts)
            elif isinstance(child, ast.ClassDef):
                visit_class(child, context_parts)
            else:
                # class attributes, docstrings, etc.
                add_unit(child, context, "class_member")

    # module-level statements
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            visit_function(node, [])
        elif isinstance(node, ast.ClassDef):
            visit_class(node, [])
        else:
            # imports, constants, assignments, module docstrings, etc.
            add_unit(node, "Module", "module")

    return sorted(units, key=lambda unit: (unit.start_index, unit.end_index))


def get_markdown_units(source: str) -> List[Unit]:
    """Extract structure-aware units from Markdown source."""

    md = MarkdownIt().enable("table")
    tokens = md.parse(source)

    line_offsets = build_line_offsets(source)

    heading_stack: List[Tuple[int, str]] = []
    units: List[Unit] = []

    containers = {
        "bullet_list_open": "list",
        "ordered_list_open": "list",
        "blockquote_open": "blockquote",
        "table_open": "table",
    }

    blocks = {
        "paragraph_open": "paragraph",
        "fence": "code",
        "code_block": "code",
        "html_block": "html",
    }

    def current_context() -> str:
        return " > ".join(
            heading for _, heading in heading_stack
        )

    def add_unit(
        token: Token,
        context: str,
        unit_type: str
    ) -> None:

        if token.map is None:
            return

        start_line, end_line = token.map

        start = line_offsets[start_line]
        end = line_offsets[end_line]

        if start >= end:
            return

        units.append(
            Unit(
                start,
                end,
                source[start:end],
                context,
                unit_type
            )
        )

    i = 0

    while i < len(tokens):

        token = tokens[i]

        # Headings: actual source units.
        if token.type == "heading_open":

            level = int(token.tag[1])
            heading = tokens[i + 1].content.strip()

            while (
                heading_stack
                and heading_stack[-1][0] >= level
            ):
                heading_stack.pop()

            heading_stack.append((level, heading))

            add_unit(
                token,
                current_context(),
                "heading"
            )

            i += 1
            continue

        context = current_context()

        # Lists, tables and blockquotes: complete structures.
        if token.type in containers:

            unit_type = containers[token.type]

            add_unit(token, context, unit_type)

            opening_type = token.type
            closing_type = opening_type.replace(
                "_open", "_close"
            )

            depth = 1
            i += 1

            while i < len(tokens) and depth > 0:

                current = tokens[i]

                if current.type == opening_type:
                    depth += 1

                elif current.type == closing_type:
                    depth -= 1

                i += 1

            continue

        # Extract individual blocks.
        if token.type in blocks:

            add_unit(
                token,
                context,
                blocks[token.type]
            )

        i += 1

    return sorted(
        units,
        key=lambda unit: (
            unit.start_index,
            unit.end_index
        )
    )


def assemble_chunks(
    source: str,
    doc_id: str,
    units: List[Unit],
    chunk_id: int,
    max_chars: int = 2000,
    overlap_units: int = 1,
    target_chars: int = 1200
) -> List[Chunk]:
    """Assemble structure-aware chunks."""

    chunks: List[Chunk] = []

    # Split oversized units before assembly.
    normalized_units: List[Unit] = []

    for unit in units:
        normalized_units.extend(
            split_oversized_unit(
                source,
                unit,
                max_chars
            )
        )

    normalized_units.sort(
        key=lambda u: (u.start_index, u.end_index)
    )

    current: List[Unit] = []

    def get_top_level(context: str) -> str:
        parts = [
            part.strip()
            for part in context.split(">")
            if part.strip()
        ]
        return parts[0] if parts else ""

    def get_context(units_to_use: List[Unit]) -> str:
        contexts = dict.fromkeys(
            u.context
            for u in units_to_use
            if u.context
        )
        return " | ".join(contexts)

    def save_chunk(units_to_save: List[Unit]) -> None:
        nonlocal chunk_id

        if not units_to_save:
            return

        start = units_to_save[0].start_index
        end = units_to_save[-1].end_index

        content = source[start:end]

        if len(content) > max_chars:
            raise ValueError(
                f"Chunk exceeds maximum size: {len(content)}"
            )

        context = get_context(units_to_save)

        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                content=content,
                start_index=start,
                end_index=end,
                context=context,
                max_chars=max_chars
            )
        )

        chunk_id += 1

    for unit in normalized_units:

        if not current:
            current.append(unit)
            continue

        first = current[0]
        previous = current[-1]

        candidate_size = (
            unit.end_index - first.start_index
        )

        gap = unit.start_index - previous.end_index

        same_section = (
            get_top_level(previous.context)
            == get_top_level(unit.context)
        )

        can_merge = (
            same_section
            and candidate_size <= max_chars
            and 0 <= gap <= 200
        )

        if can_merge and candidate_size <= target_chars:
            current.append(unit)
            continue

        previous_units = current.copy()

        save_chunk(previous_units)

        # Carry last meaningful unit into next chunk.
        overlap = []

        if same_section and overlap_units > 0:
            previous_unit = previous_units[-1]

            overlap_size = (
                unit.end_index - previous_unit.start_index
            )

            if overlap_size <= max_chars:
                overlap = [previous_unit]

        current = overlap + [unit]

    save_chunk(current)

    return chunks
