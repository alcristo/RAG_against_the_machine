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
    start: int,
    end: int,
    max_chars: int = 2000
) -> Any:
    """Yield bounded character ranges for an oversized source unit."""
    while end - start > max_chars:
        limit = start + max_chars

        split_at = source.rfind("\n", start, limit)

        if split_at <= start or split_at < start + max_chars // 2:
            split_at = limit
        else:
            split_at += 1

        yield start, split_at
        start = split_at

    if start < end:
        yield start, end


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
    """Extract block and container units from Markdown source."""
    md = MarkdownIt().enable("table")
    tokens = md.parse(source)

    line_offsets = build_line_offsets(source)
    heading_stack: List[Tuple[int, str]] = []
    units: List[Unit] = []
    i = 0

    # extract as complete blocks
    containers = {
        "bullet_list_open": "list",
        "ordered_list_open": "list",
        "blockquote_open": "blockquote",
        "table_open": "table"
    }

    # individual blocks
    blocks = {
        "paragraph_open": "paragraph",
        "fence": "code",
        "code_block": "code",
        "html_block": "html"
    }

    def add_unit(token: Token, context: str, unit_type: str) -> None:
        """Append a mapped Markdown token as a source unit."""
        if token.map is None:
            return

        start_line, end_line = token.map
        start = line_offsets[start_line]
        end = line_offsets[end_line]

        if start >= end:
            return

        units.append(Unit(start, end, source[start:end], context, unit_type))

    i = 0

    while i < len(tokens):
        token = tokens[i]

        # update heading hierarchy
        if token.type == "heading_open":
            level = int(token.tag[1])

            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()

            heading = tokens[i + 1].content

            heading_stack.append((level, heading))

            i += 1
            continue

        context = " > ".join([head for _, head in heading_stack])

        # extract containers
        if token.type in containers:
            unit_type = containers[token.type]

            add_unit(token, context, unit_type)

            # skip nested tokens until closing token
            depth = 1
            opening_type = token.type
            closing_type = opening_type.replace("_open", "_close")

            i += 1

            while i < len(tokens) and depth > 0:
                current = tokens[i]

                if current.type == opening_type:
                    depth += 1
                elif current.type == closing_type:
                    depth -= 1

                i += 1

            continue

        # individual blocks
        if token.type in blocks:
            add_unit(token, context, blocks[token.type])

        i += 1

    return sorted(units, key=lambda unit: unit.start_index)


def assemble_chunks(
    source: str,
    doc_id: str,
    units: List[Unit],
    chunk_id: int,
    max_chars: int = 2000,
    overlap_units: int = 1
) -> List[Chunk]:
    """Combine source units into bounded chunks with context."""
    chunks: List[Chunk] = []
    current_units: List[Unit] = []

    def save_chunk() -> None:
        """Save accumulated units as one chunk and advance the ID."""
        nonlocal chunk_id
        if not current_units:
            return

        start = current_units[0].start_index
        end = current_units[-1].end_index
        content = source[start:end]
        if len(content) > max_chars:
            raise ValueError(
                f"Chunk {chunk_id} exceeds maximum size: "
                f"{len(content)} > {max_chars}"
            )
        contexts = list(Dict.fromkeys(
            unit.context for unit in current_units if unit.context
        ))
        context = " | ".join(contexts)
        chunks.append(Chunk(
            chunk_id, doc_id, content, start, end, context, max_chars
        ))
        chunk_id += 1

    for unit in units:

        # oversized units: split
        if len(unit.content) > max_chars:

            # save previously accumulated units
            save_chunk()
            current_units = []

            # split unit
            for start, end in split_oversized_unit(
                source, unit.start_index, unit.end_index, max_chars
            ):
                split_unit = Unit(
                    start,
                    end,
                    source[start:end],
                    unit.context,
                    unit.unit_type
                )
                current_units.append(split_unit)
                save_chunk()
                current_units = []
            continue

        if not current_units:
            current_units.append(unit)
            continue

        candidate_start = current_units[0].start_index
        candidate_end = unit.end_index
        candidate_size = candidate_end - candidate_start
        same_context = current_units[-1].context == unit.context

        if candidate_size <= max_chars and same_context:
            current_units.append(unit)
        else:
            previous_units = current_units.copy()
            save_chunk()

            overlap: List[Unit] = []
            for previous in reversed(previous_units):
                if len(overlap) >= overlap_units:
                    break

                candidate_overlap = [previous] + overlap

                overlap_start = candidate_overlap[0].start_index
                overlap_size = unit.end_index - overlap_start

                if overlap_size > max_chars:
                    break

                overlap = candidate_overlap

            # start new chunk with overlap
            current_units = overlap + [unit]

    save_chunk()

    return chunks
