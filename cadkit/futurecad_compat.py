"""Compatibility helpers and AST transpiler for FutureCAD rewritten programs.

FutureCAD's ``rewritten/*.parquet`` scripts import ``cq_monkey_patch`` and rely
on a small set of extensions that standard CadQuery (and ACE4CAD's sandbox) do
not ship out of the box:

* ``cq.Workplane('-XY'|'-XZ'|'-YZ', ...)`` negative-normal workplanes;
* ``.extrude_bidir(distance=(d_pos, d_neg), ...)``;
* ``.revolve_bidir(angleDegrees=(a_pos, a_neg), axisPoint=..., axisDir=...)``;
* ``cq.Query(...)`` + ``.filletQ`` / ``.chamferQ`` / ``.shellQ`` semantic
  primitive queries (which require FutureCAD's BRepGround model).

This module provides:

* :func:`inspect_futurecad_code` — fast regex/substring feature detection used
  when scanning 4k–10k parquet rows per shard without invoking ``ast.parse``.
* :func:`transpile_futurecad_code` — AST rewriter emitting standalone,
  ``cadkit.sandbox.check_program_source``-clean standard CadQuery code ending
  with ``result = model``.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Tuple

__all__ = [
    "inspect_futurecad_code",
    "transpile_futurecad_code",
]

_COPY_IMPORT_RE = re.compile(r"__import__\(\s*['\"]copy['\"]\s*\)\s*\.deepcopy\(")

_NEG_PLANE_NAMES = frozenset({"-XY", "-XZ", "-YZ"})
_QUERY_METHODS = frozenset({"filletQ", "chamferQ", "shellQ"})

_HELPER_WORKPLANE = """def fc_workplane(plane, origin=(0, 0, 0)):
    if plane == '-XY':
        return cq.Workplane(cq.Plane(origin=origin, xDir=(1, 0, 0), normal=(0, 0, -1)))
    if plane == '-XZ':
        return cq.Workplane(cq.Plane(origin=origin, xDir=(1, 0, 0), normal=(0, 1, 0)))
    if plane == '-YZ':
        return cq.Workplane(cq.Plane(origin=origin, xDir=(0, 1, 0), normal=(-1, 0, 0)))
    return cq.Workplane(plane, origin=origin)
"""

_HELPER_EXTRUDE_BIDIR = """def fc_extrude_bidir(wp, distance=(0, 0), combine=True, clean=True, both=False, taper=None):
    if isinstance(distance, (int, float)):
        d1, d2 = float(distance), 0.0
    else:
        d1, d2 = float(distance[0]), float(distance[1])
    eps = 1e-9
    if abs(d1) <= eps and abs(d2) <= eps:
        raise ValueError('extrude_bidir requires non-zero distance')
    if abs(d1) > eps and abs(d2) > eps:
        if abs(d1 - d2) <= eps:
            return wp.extrude(d1, combine=combine, clean=clean, both=True, taper=taper)
        wp2 = cq.Workplane(wp.plane)
        wp2.ctx.pendingWires = list(wp.ctx.pendingWires)
        wp2.ctx.pendingEdges = list(wp.ctx.pendingEdges)
        s1 = wp.extrude(d1, combine=False, clean=clean, taper=taper)
        s2 = wp2.extrude(-d2, combine=False, clean=clean, taper=taper)
        return s1.union(s2)
    dist = d1 if abs(d1) > eps else -d2
    return wp.extrude(dist, combine=combine, clean=clean, taper=taper)
"""

_HELPER_REVOLVE_BIDIR = """def fc_revolve_bidir(wp, angleDegrees=(360, 0), axisPoint=(0, 0, 0), axisDir=(0, 0, 1), combine=True, clean=True):
    if isinstance(angleDegrees, (int, float)):
        a1, a2 = float(angleDegrees), 0.0
    else:
        a1, a2 = float(angleDegrees[0]), float(angleDegrees[1])
    eps = 1e-9
    p0 = wp.plane.toLocalCoords(cq.Vector(axisPoint[0], axisPoint[1], axisPoint[2]))
    p1 = wp.plane.toLocalCoords(cq.Vector(axisPoint[0] + axisDir[0], axisPoint[1] + axisDir[1], axisPoint[2] + axisDir[2]))
    s_pt = (p0.x, p0.y)
    e_pt = (p1.x, p1.y)
    if abs(a1) <= eps and abs(a2) <= eps:
        raise ValueError('revolve_bidir requires non-zero angle')
    if a1 >= 0.0 and a2 >= 0.0 and (a1 + a2) >= 360.0 - 1e-6:
        return wp.revolve(360.0, s_pt, e_pt, combine=combine, clean=clean)
    if abs(a1) > eps and abs(a2) > eps:
        wp2 = cq.Workplane(wp.plane)
        wp2.ctx.pendingWires = list(wp.ctx.pendingWires)
        wp2.ctx.pendingEdges = list(wp.ctx.pendingEdges)
        r1 = wp.revolve(a1, s_pt, e_pt, combine=False, clean=clean)
        r2 = wp2.revolve(a2, e_pt, s_pt, combine=False, clean=clean)
        return r1.union(r2)
    if abs(a1) > eps:
        return wp.revolve(a1, s_pt, e_pt, combine=combine, clean=clean)
    return wp.revolve(a2, e_pt, s_pt, combine=combine, clean=clean)
"""


def inspect_futurecad_code(code: str) -> Dict[str, Any]:
    """Fast static inspection of a FutureCAD CadQuery script (no AST parse)."""
    text = code or ""
    has_query = (
        "cq.Query" in text
        or ".filletQ(" in text
        or ".chamferQ(" in text
        or ".shellQ(" in text
    )
    has_revolve = "revolve_bidir" in text or ".revolve(" in text
    has_extrude_bidir = "extrude_bidir" in text
    has_neg_plane = any(
        f"'{name}'" in text or f'"{name}"' in text for name in _NEG_PLANE_NAMES
    )
    ops: List[str] = []
    if "extrude" in text:
        ops.append("extrude")
    if has_revolve:
        ops.append("revolve")
    if ".cut(" in text:
        ops.append("cut")
    if ".union(" in text:
        ops.append("union")
    if ".intersect(" in text:
        ops.append("intersect")
    if "fillet" in text:
        ops.append("fillet")
    if "chamfer" in text:
        ops.append("chamfer")
    if "shell" in text:
        ops.append("shell")
    if ".spline(" in text:
        ops.append("spline")
    if has_query:
        ops.append("cq.Query")

    return {
        "has_query": has_query,
        "has_revolve": has_revolve,
        "has_extrude_bidir": has_extrude_bidir,
        "has_neg_plane": has_neg_plane,
        "ops": ops,
        "code_lines": len(text.splitlines()),
    }


class _FutureCadRewriter(ast.NodeTransformer):
    def __init__(self, *, allow_query_noop: bool) -> None:
        self.allow_query_noop = allow_query_noop
        self.uses_workplane = False
        self.uses_extrude_bidir = False
        self.uses_revolve_bidir = False
        self.saw_query = False

    def visit_Import(self, node: ast.Import) -> Any:
        names = [alias for alias in node.names if alias.name != "cq_monkey_patch"]
        if not names:
            return None
        node.names = names
        return node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> Any:
        if (node.module or "").split(".")[0] == "cq_monkey_patch":
            return None
        return node

    def visit_Call(self, node: ast.Call) -> Any:
        self.generic_visit(node)
        func = node.func
        if isinstance(func, ast.Attribute):
            attr = func.attr
            # cq.Workplane('-XY', ...) -> fc_workplane('-XY', ...)
            if (
                attr == "Workplane"
                and isinstance(func.value, ast.Name)
                and func.value.id == "cq"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and node.args[0].value in _NEG_PLANE_NAMES
            ):
                self.uses_workplane = True
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="fc_workplane", ctx=ast.Load()),
                        args=node.args,
                        keywords=node.keywords,
                    ),
                    node,
                )

            if attr == "extrude_bidir":
                self.uses_extrude_bidir = True
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="fc_extrude_bidir", ctx=ast.Load()),
                        args=[func.value] + node.args,
                        keywords=node.keywords,
                    ),
                    node,
                )

            if attr == "revolve_bidir":
                self.uses_revolve_bidir = True
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="fc_revolve_bidir", ctx=ast.Load()),
                        args=[func.value] + node.args,
                        keywords=node.keywords,
                    ),
                    node,
                )

            if attr in _QUERY_METHODS:
                if not self.allow_query_noop:
                    raise ValueError(
                        "Program uses cq.Query (requires BRepGround)"
                    )
                self.saw_query = True
                return ast.copy_location(func.value, node)

            if (
                attr == "Query"
                and isinstance(func.value, ast.Name)
                and func.value.id == "cq"
            ):
                if not self.allow_query_noop:
                    raise ValueError(
                        "Program uses cq.Query (requires BRepGround)"
                    )
                self.saw_query = True
                return ast.copy_location(ast.Constant(value=None), node)

        return node


def _has_top_level_assignment(tree: ast.Module, name: str) -> bool:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return True
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.target.id == name:
                return True
    return False


def transpile_futurecad_code(
    code: str, *, allow_query_noop: bool = False
) -> Tuple[str, List[str]]:
    """Convert a FutureCAD rewritten script into sandbox-safe standard CadQuery.

    Returns ``(transpiled_code, warnings)``.
    """
    text = code or ""
    if not text.strip():
        raise ValueError("Empty FutureCAD program")

    text = _COPY_IMPORT_RE.sub("copy.deepcopy(", text)
    needs_copy = "copy.deepcopy(" in text and not re.search(
        r"(?m)^\s*import\s+copy\b", text
    )
    if needs_copy:
        text = "import copy\n" + text

    tree = ast.parse(text, filename="futurecad_program.py")
    rewriter = _FutureCadRewriter(allow_query_noop=allow_query_noop)
    tree = rewriter.visit(tree)
    ast.fix_missing_locations(tree)

    has_result = _has_top_level_assignment(tree, "result")
    has_model = _has_top_level_assignment(tree, "model")

    body = ast.unparse(tree)
    lines = body.splitlines()

    # Ensure ``import cadquery as cq`` is present before helpers that reference ``cq``
    needs_helpers = (
        rewriter.uses_workplane
        or rewriter.uses_extrude_bidir
        or rewriter.uses_revolve_bidir
    )
    if needs_helpers and not any(
        re.match(r"^\s*import\s+cadquery\b", ln) for ln in lines
    ):
        lines.insert(0, "import cadquery as cq")

    helpers: List[str] = []
    if rewriter.uses_workplane:
        helpers.append(_HELPER_WORKPLANE.rstrip())
    if rewriter.uses_extrude_bidir:
        helpers.append(_HELPER_EXTRUDE_BIDIR.rstrip())
    if rewriter.uses_revolve_bidir:
        helpers.append(_HELPER_REVOLVE_BIDIR.rstrip())

    if helpers:
        insert_at = 0
        for idx, line in enumerate(lines):
            if line.startswith(("import ", "from ")):
                insert_at = idx + 1
            elif line.strip():
                break
        block = ["", *("\n\n".join(helpers)).splitlines(), ""]
        lines = lines[:insert_at] + block + lines[insert_at:]

    out_code = "\n".join(lines).rstrip()
    if not has_result and has_model:
        out_code = out_code + "\n\nresult = model"
    out_code = out_code + "\n"

    warnings: List[str] = []
    if rewriter.saw_query:
        warnings.append(
            "Program contains cq.Query semantic features (filletQ/chamferQ/shellQ); skipped in standalone preview"
        )
    return out_code, warnings
