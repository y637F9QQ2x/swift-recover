"""Keep the fake Binary Ninja API honest: compare it, and the plugin's calls, with the real Python API sources.

The real sources are only parsed (``ast``), never imported, so no Binary Ninja
core or license is needed.  The module is skipped when no installation is
found; set ``BN_PYTHON_API`` to the directory that contains ``binaryninja/``
to check a specific installation.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
from pathlib import Path

import binaryninja as fake
import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "swift_recover"
SOURCES = (PACKAGE / "bn_adapter.py", PACKAGE / "plugin.py")


def _candidates():
    if os.environ.get("BN_PYTHON_API"):
        yield Path(os.environ["BN_PYTHON_API"])
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield Path(local) / "Programs" / "Vector35" / "BinaryNinja" / "python"
    for env in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(env):
            yield Path(os.environ[env]) / "Vector35" / "BinaryNinja" / "python"
    yield Path("/Applications/Binary Ninja.app/Contents/Resources/python")
    yield Path.home() / "binaryninja" / "python"
    yield Path("/opt/binaryninja/python")


API = next((p / "binaryninja" for p in _candidates() if (p / "binaryninja" / "binaryview.py").is_file()), None)
pytestmark = pytest.mark.skipif(API is None, reason="no Binary Ninja Python API sources found")

MODULE_FUNCTIONS = {
    "log.py": ["log_debug", "log_info", "log_warn", "log_error"],
    "interaction.py": ["get_save_filename_input", "show_message_box", "show_markdown_report"],
    "__init__.py": ["core_ui_enabled"],
}
CLASS_METHODS = {
    ("plugin.py", "PluginCommand"): ["register"],
    ("settings.py", "Settings"): ["register_group", "register_setting", "contains", "get_bool", "set_bool"],
    ("plugin.py", "BackgroundTask"): ["__init__", "finish", "cancel"],
    ("plugin.py", "BackgroundTaskThread"): ["__init__", "run", "start", "join"],
    ("binaryview.py", "BinaryView"): ["read", "get_symbols", "get_symbol_at", "define_user_symbol", "get_comment_at",
                                      "set_comment_at", "get_data_var_at", "define_user_data_var",
                                      "parse_type_string", "parse_types_from_string", "define_user_type",
                                      "define_user_types", "get_type_by_name", "bulk_modify_symbols",
                                      "add_user_data_ref", "store_metadata", "query_metadata",
                                      "undoable_transaction", "begin_undo_actions", "commit_undo_actions",
                                      "revert_undo_actions", "show_markdown_report", "define_auto_symbol",
                                      "is_valid_offset"],
    ("types.py", "Symbol"): ["__init__"],
    ("types.py", "Type"): ["array", "char", "int", "bool", "void", "float", "pointer_of_width",
                           "named_type_reference"],
    ("types.py", "TypeBuilder"): ["immutable_copy"],
    ("types.py", "StructureBuilder"): ["create", "add_member_at_offset"],
    ("types.py", "EnumerationBuilder"): ["create", "append"],
    ("demangle.py", "DemanglerConfig"): ["for_binary_view"],
    ("demangle.py", "CoreDemangler"): ["demangle"],
    ("demangle.py", "_DemanglerMetaclass"): ["get"],
}
CLASS_ATTRIBUTES = {
    ("binaryview.py", "BinaryView"): ["start", "end", "arch", "file", "segments", "sections", "address_size",
                                      "endianness", "session_data", "view_type"],
    ("binaryview.py", "Segment"): ["start", "end", "data_length", "readable", "writable", "executable"],
    ("binaryview.py", "Section"): ["name", "start", "end", "semantics"],
    ("filemetadata.py", "FileMetadata"): ["filename", "session_id"],
    ("binaryview.py", "CoreDataVariable"): ["type", "address", "auto_discovered"],
    ("types.py", "CoreSymbol"): ["name", "raw_name", "address", "auto", "type"],
    ("types.py", "Type"): ["type_class", "width"],
    ("types.py", "StructureType"): ["members"],
    ("plugin.py", "BackgroundTask"): ["progress", "cancelled"],
    ("demangle.py", "DemangleResult"): ["type", "name"],
}
ENUMS = ["Endianness", "MessageBoxButtonSet", "MessageBoxIcon", "SegmentFlag", "SymbolType", "SettingsScope",
         "TypeClass", "NamedTypeReferenceClass", "StructureVariant", "SectionSemantics"]


@functools.lru_cache(maxsize=None)
def _tree(name):
    return ast.parse((API / name).read_text(encoding="utf-8"))


def _real_params(node):
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return names + [a.arg for a in args.kwonlyargs]


def _fake_params(func):
    params = list(inspect.signature(func).parameters.values())
    return [p.name for p in params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def _class(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def _method(module, cls, name):
    return next(n for n in _class(_tree(module), cls).body if isinstance(n, ast.FunctionDef) and n.name == name)


@pytest.mark.parametrize("module, name", [(m, n) for m, names in MODULE_FUNCTIONS.items() for n in names])
def test_module_functions(module, name):
    real = next(n for n in _tree(module).body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert _fake_params(getattr(fake, name)) == _real_params(real)


@pytest.mark.parametrize("module, cls, name", [(m, c, n) for (m, c), names in CLASS_METHODS.items() for n in names])
def test_class_methods(module, cls, name):
    real = _method(module, cls, name)
    method = inspect.getattr_static(getattr(fake, cls), name)
    if isinstance(method, (classmethod, staticmethod)):
        method = method.__func__
    params = _fake_params(method)
    if params and params[0] in ("self", "cls"):
        params = params[1:]
    real_params = [p for p in _real_params(real) if p != "handle"]
    assert params[:len(real_params)] == real_params


@pytest.mark.parametrize("module, cls, name",
                         [(m, c, n) for (m, c), names in CLASS_ATTRIBUTES.items() for n in names])
def test_attributes_used_by_the_plugin_exist(module, cls, name):
    real = _class(_tree(module), cls)
    defined = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    annotated = {n.target.id for n in real.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    assert name in defined | annotated, f"{cls}.{name} is not defined by the real API"


def test_type_parser_result_fields():
    real = _class(_tree("typeparser.py"), "BasicTypeParserResult")
    fields = [n.target.id for n in real.body if isinstance(n, ast.AnnAssign)]
    assert fields == ["types", "variables", "functions"]
    assert set(inspect.signature(fake.BasicTypeParserResult).parameters) == set(fields)


@pytest.mark.parametrize("name", ENUMS)
def test_enum_values(name):
    real = _class(_tree("enums.py"), name)
    values = {t.targets[0].id: ast.literal_eval(t.value) for t in real.body
              if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)}
    assert {m.name: int(m.value) for m in getattr(fake, name)}.items() <= values.items()


def _star_exports(module):
    tree = _tree(f"{module}.py")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return set(ast.literal_eval(node.value))
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")}


def _exported_names():
    names = set()
    for node in _tree("__init__.py").body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 1 and (API / f"{node.module}.py").is_file():
            if any(alias.name == "*" for alias in node.names):
                names |= _star_exports(node.module)
            else:
                names.update(alias.asname or alias.name for alias in node.names)
    return names


def test_every_binaryninja_name_the_plugin_uses_is_exported():
    used = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "bn":
                used.add(node.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and \
                    len(node.args) >= 2 and isinstance(node.args[0], ast.Name) and node.args[0].id == "bn" and \
                    isinstance(node.args[1], ast.Constant):
                used.add(node.args[1].value)
    assert used >= {"PluginCommand", "Settings", "BackgroundTaskThread", "Symbol", "SymbolType", "Type", "log_info",
                    "StructureBuilder", "EnumerationBuilder", "QualifiedName", "TypeClass", "NamedTypeReferenceClass",
                    "StructureVariant", "SectionSemantics", "Demangler", "DemanglerConfig", "core_ui_enabled"}
    assert used <= _exported_names(), used - _exported_names()
    assert used <= set(dir(fake))


def test_bv_methods_the_plugin_calls_exist_in_the_real_api():
    """Every ``bv.<method>(...)`` (also through ``getattr(bv, "...")``) is a real BinaryView member."""
    real = _class(_tree("binaryview.py"), "BinaryView")
    defined = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    called = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                    isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "bv":
                called.add(node.func.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                    isinstance(node.func.value, ast.Name) and node.func.value.id == "bv":
                called.add(node.func.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and \
                    len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and \
                    ((isinstance(node.args[0], ast.Name) and node.args[0].id == "bv") or
                     (isinstance(node.args[0], ast.Attribute) and node.args[0].attr == "bv")):
                called.add(node.args[1].value)
    assert {"define_user_types", "bulk_modify_symbols", "add_user_data_ref", "get_type_by_name",
            "view_type"} <= called
    assert called and called <= defined, called - defined


def _bn_calls(*path):
    """Calls of ``bn.<path...>(...)`` in the plugin sources."""
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            parts = []
            target = node.func
            while isinstance(target, ast.Attribute):
                parts.append(target.attr)
                target = target.value
            if isinstance(target, ast.Name) and target.id == "bn" and tuple(reversed(parts)) == path:
                yield node


def _fits(node, real):
    params = [p for p in _real_params(real) if p != "handle"]
    assert len(node.args) <= len(params), (ast.unparse(node), params)
    assert all(k.arg in params for k in node.keywords), (ast.unparse(node), params)


@pytest.mark.parametrize("path, module, cls, method", [
    (("Type", "array"), "types.py", "Type", "array"),
    (("Type", "int"), "types.py", "Type", "int"),
    (("Type", "bool"), "types.py", "Type", "bool"),
    (("Type", "void"), "types.py", "Type", "void"),
    (("Type", "float"), "types.py", "Type", "float"),
    (("Type", "pointer_of_width"), "types.py", "Type", "pointer_of_width"),
    (("Type", "named_type_reference"), "types.py", "Type", "named_type_reference"),
    (("StructureBuilder", "create"), "types.py", "StructureBuilder", "create"),
    (("EnumerationBuilder", "create"), "types.py", "EnumerationBuilder", "create"),
    (("QualifiedName",), "types.py", "QualifiedName", "__init__"),
    (("Symbol",), "types.py", "Symbol", "__init__"),
    (("Settings",), "settings.py", "Settings", "__init__"),
])
def test_type_and_object_constructors_fit_the_real_signatures(path, module, cls, method):
    calls = list(_bn_calls(*path))
    assert calls, path
    real = _method(module, cls, method)
    for node in calls:
        _fits(node, real)


def test_plugin_call_sites_fit_the_real_signatures():
    """Positional and keyword arguments of ``bn.<function>(...)`` calls fit the real parameter lists."""
    targets = {
        "log_debug": ("log.py", None, "log_debug"), "log_info": ("log.py", None, "log_info"),
        "log_warn": ("log.py", None, "log_warn"), "log_error": ("log.py", None, "log_error"),
        "show_message_box": ("interaction.py", None, "show_message_box"),
        "show_markdown_report": ("interaction.py", None, "show_markdown_report"),
        "get_save_filename_input": ("interaction.py", None, "get_save_filename_input"),
    }
    seen = set()
    for name, (module, cls, function) in targets.items():
        body = _class(_tree(module), cls).body if cls else _tree(module).body
        real = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == function)
        for node in _bn_calls(name):
            seen.add(name)
            _fits(node, real)
    assert {"show_message_box", "get_save_filename_input", "show_markdown_report"} <= seen


def test_builder_methods_the_adapter_calls():
    adapter = (PACKAGE / "bn_adapter.py").read_text(encoding="utf-8")
    assert ".add_member_at_offset(member.name, _member_type(member.bn, ptrsize), member.offset)" in adapter
    assert "builder.append(name, value)" in adapter and "builder.immutable_copy()" in adapter
    assert _real_params(_method("types.py", "StructureBuilder", "add_member_at_offset"))[:3] == ["name", "type",
                                                                                                 "offset"]
    assert _real_params(_method("types.py", "EnumerationBuilder", "append"))[:2] == ["name", "value"]
    assert _real_params(_method("types.py", "Type", "array")) == ["type", "count"]
    assert "bn.Type.array(bn.Type.int(1, False), " in adapter


def test_define_user_types_takes_a_list_of_names_and_types():
    real = _method("binaryview.py", "BinaryView", "define_user_types")
    assert _real_params(real) == ["types", "progress_func"]
    source = ast.unparse(real)
    assert "type_obj.handle" in source  # a builder has no handle: the adapter passes immutable copies


def test_demangler_lookup_and_result():
    meta = _method("demangle.py", "_DemanglerMetaclass", "get")
    assert _real_params(meta) == ["name", "default"]
    result = _class(_tree("demangle.py"), "DemangleResult")
    fields = [n.target.id for n in result.body if isinstance(n, ast.AnnAssign)]
    assert fields == ["type", "name"] and list(fake.DemangleResult._fields) == fields
