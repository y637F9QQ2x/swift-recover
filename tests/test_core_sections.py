from __future__ import annotations

import pytest

from swift_recover.core.sections import ELF_NAMES, KEYS, MACHO_NAMES, canonical, locate


@pytest.mark.parametrize("name, expected", [
    ("__swift5_types", "__swift5_types"),
    ("__TEXT.__swift5_types", "__swift5_types"),
    ("__TEXT,__swift5_fieldmd", "__swift5_fieldmd"),
    ("__DATA_CONST.__swift5_proto", "__swift5_proto"),
    (".swift5_fieldmd", "swift5_fieldmd"),
    ("swift5_fieldmd", "swift5_fieldmd"),
    (".rela.swift5_fieldmd", "rela.swift5_fieldmd"),
    ("text.__swift5_types", "text.__swift5_types"),
    ("__TEXT.", "__TEXT."),
    ("  __swift5_types ", "__swift5_types"),
])
def test_canonical(name, expected):
    assert canonical(name) == expected


def test_tables_cover_every_key():
    assert set(MACHO_NAMES.values()) == set(KEYS)
    assert set(ELF_NAMES.values()) == set(KEYS) - {"types2"}


def test_locate_macho_variants_and_duplicates():
    found = locate([("__swift5_types", 0x100, 0x108), ("__TEXT.__swift5_types", 0x200, 0x204),
                    ("__TEXT,__swift5_types2", 0x300, 0x304), ("__TEXT,__swift5_fieldmd", 0x400, 0x410),
                    ("__swift5_reflstr", 0x500, 0x503), ("__text", 0, 0x100), ("__swift5_types", 0x100, 0x108)])
    assert found.fmt == "mach-o" and found.get("types") == ((0x100, 0x108), (0x200, 0x204))
    assert found.get("types2") == ((0x300, 0x304),) and found.get("fieldmd") == ((0x400, 0x410),)
    assert found.get("reflstr") == ((0x500, 0x503),)  # a string section keeps its odd size
    assert found.get("assocty") == () and not found.empty and found.legacy == () and found.warnings == ()


def test_locate_elf_and_odd_sizes():
    found = locate([("swift5_type_metadata", 0x10, 0x1B), ("swift5_protocols", 0x20, 0x22),
                    (".swift5_protocol_conformances", 0x30, 0x34), ("swift5_assocty", 0x40, 0x40)])
    assert found.fmt == "elf"
    assert found.get("types") == ((0x10, 0x18),) and found.get("protos") == ()
    assert found.get("proto") == ((0x30, 0x34),) and found.get("assocty") == ()
    assert len(found.warnings) == 2 and "not a multiple of 4" in found.warnings[0]


def test_locate_symbol_fallback():
    symbols = [("__start_swift5_type_metadata", 0x1000), ("__stop_swift5_type_metadata", 0x1010),
               ("__start_swift5_fieldmd", 0x2000), ("__stop_swift5_fieldmd", 0x1FF0),
               ("__start_swift5_assocty", 0x3000), ("main", 0x10), ("__start_swift5_proto", "bad"), "junk",
               (None, 5), ("__start_swift5_type_metadata", 0x9999)]
    found = locate([], symbols)
    assert found.fmt == "elf" and found.get("types") == ((0x1000, 0x1010),)
    assert found.get("fieldmd") == () and any("__stop_swift5_fieldmd" in w for w in found.warnings)
    assert found.get("assocty") == ()
    # sections win over the symbols
    assert locate([("swift5_type_metadata", 0x50, 0x54)], symbols).get("types") == ((0x50, 0x54),)


def test_locate_legacy_bad_entries_and_nothing():
    found = locate([("__swift3_typeref", 0, 4), ("__TEXT.__swift4_fieldmd", 4, 8), ("swift3_fieldmd", 8, 12),
                    ("__swift5_types", 0x10, 0x8), ("__swift5_proto", -4, 4), ("bad",), None,
                    ("__swift5_protos", "x", 5)])
    assert found.fmt == "mach-o" and found.empty
    assert found.legacy == ("__swift3_typeref", "__TEXT.__swift4_fieldmd", "swift3_fieldmd")
    assert sum("invalid range" in w for w in found.warnings) == 2
    assert sum("could not be read" in w for w in found.warnings) == 3
    nothing = locate([(".text", 0, 10)])
    assert nothing.fmt is None and nothing.empty and nothing.legacy == ()


def test_locate_caps_the_number_of_sections():
    found = locate((("__swift5_reflstr", i, i + 1) for i in range(5000)))
    assert any("more than 4096 Swift sections" in w for w in found.warnings)
    assert len(found.get("reflstr")) == 4096


def test_other_sections_do_not_count_against_the_swift_section_cap():
    # An ELF object built with -ffunction-sections: thousands of sections that sort before the Swift ones.
    sections = [(f".text.f{i:05}", 0x100000 + 16 * i, 0x100000 + 16 * i + 16) for i in range(10000)]
    sections += [("swift5_type_metadata", 0x10, 0x18), ("swift5_fieldmd", 0x20, 0x40)]
    found = locate(sections)
    assert found.fmt == "elf" and found.warnings == ()
    assert found.get("types") == ((0x10, 0x18),) and found.get("fieldmd") == ((0x20, 0x40),)


def test_locate_bounds_the_entries_it_looks_at(monkeypatch):
    from swift_recover.core import sections as module

    monkeypatch.setattr(module, "_MAX_SECTIONS", 100)
    found = locate([("x", i, i + 1) for i in range(200)] + [("swift5_fieldmd", 0, 4)])
    assert any("more than 100 sections" in w for w in found.warnings) and found.get("fieldmd") == ()


def test_locate_lists_pe_coff_swift_sections_as_unsupported():
    """PE/COFF images keep the Swift 5 metadata in ``.sw5*`` sections (SwiftRT-COFF.cpp); they are named, not read."""
    found = locate([(".text", 0, 0x10), (".sw5tymd", 0x10, 0x20), (".sw5flmd", 0x20, 0x30), ("sw5prtc", 0x30, 0x34),
                    (".swift5x", 0x34, 0x38)])
    assert found.empty and found.fmt is None and found.legacy == () and found.warnings == ()
    assert found.coff == (".sw5tymd", ".sw5flmd", "sw5prtc")
    mixed = locate([(".sw5tymd", 0, 8), ("__swift5_types", 8, 12), ("__swift3_typeref", 12, 16)])
    assert not mixed.empty and mixed.coff == (".sw5tymd",) and mixed.legacy == ("__swift3_typeref",)
    assert locate([("__swift5_types", 0, 4)]).coff == ()


def test_pe_coff_sections_count_against_the_swift_section_cap():
    found = locate((f".sw5rfst{i}", i, i + 1) for i in range(5000))
    assert len(found.coff) == 4096 and any("more than 4096 Swift sections" in w for w in found.warnings)


def test_unread_sections_past_the_cap_do_not_hide_the_swift5_sections():
    # Thousands of unread names (PE/COFF, legacy, unreadable) sorted before the real Swift 5 sections.
    sections = [(f".sw5rfst{i}", i, i + 1) for i in range(5000)]
    sections += [(f"__swift3_typeref{i}", i, i + 1) for i in range(100)] + [None] * 10
    sections += [("swift5_type_metadata", 0x10, 0x18), ("swift5_fieldmd", 0x20, 0x40)]
    found = locate(sections)
    assert not found.empty and found.fmt == "elf"
    assert found.get("types") == ((0x10, 0x18),) and found.get("fieldmd") == ((0x20, 0x40),)
    assert len(found.coff) + len(found.legacy) == 4096
    assert sum("could not be read" in w for w in found.warnings) == 0
    assert any("more than 4096 Swift sections that are not read; 1014 more are not listed" in w
               for w in found.warnings)


def test_only_pe_coff_swift_names_are_listed_as_coff():
    found = locate([("sw5_custom", 0, 4), ("__DATA,sw5thing", 4, 8), ("__TEXT.sw5tymd", 8, 12), (".sw5", 12, 16),
                    (".sw5prt", 16, 20), (" .sw5bltn ", 20, 24), ("sw5test", 24, 28)])
    assert found.coff == (".sw5prt", " .sw5bltn ", "sw5test") and found.warnings == ()


def test_pe_coff_dynamic_replacement_sections_are_listed_as_coff():
    found = locate([(".sw5repl", 8, 12), (".sw5reps", 16, 20), (".sw5prt$B", 12, 16)])
    assert found.coff == (".sw5repl", ".sw5reps", ".sw5prt$B") and found.warnings == ()
