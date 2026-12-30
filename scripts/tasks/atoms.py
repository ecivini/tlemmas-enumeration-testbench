from pathlib import Path

from pysmt.fnode import FNode
from pysmt.shortcuts import read_smtlib
from tlemma_enum.util.pysmt import SuspendTypeChecking
from tlemma_enum.walkers.normalizer import NormalizerWalker


def load_problem(path: Path, queries_dir: Path | None) -> tuple[FNode, list[FNode]]:
    """Queries contribute atoms without constraining the problem."""
    with SuspendTypeChecking():
        formula = read_smtlib(str(path))
        atoms = list(formula.get_atoms())
        if queries_dir is not None:
            for query_file in sorted(queries_dir.glob("*.smt2")):
                atoms.extend(read_smtlib(str(query_file)).get_atoms())
    return formula, atoms


def normalize_atoms(atoms: list[FNode], norm: NormalizerWalker) -> list[FNode]:
    return [
        natom.arg(0) if natom.is_not() else natom
        for atom in atoms
        if not (natom := norm.normalize(atom)).is_bool_constant()
    ]
