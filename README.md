# Swift Metadata Recover

Swift Metadata Recover reads the Swift 5 reflection metadata that the Swift
compiler emits into Mach-O and ELF binaries and applies it to a Binary Ninja
view: names and record types for the metadata records, data references for
their relative pointers, Binary Ninja types for Swift structs, classes and
enums whose layout the binary states, a comment with each type's declaration
on its descriptor, and a Markdown report of every type with its fields, enum
cases, conformances and associated types.

It is pure Python and runs inside Binary Ninja on Windows, Linux and macOS. It
needs no external tool and reads everything through the view, so it also works
on a `.bndb` reopened without the original file.

All commands are in the `Plugins > Swift Metadata Recover` menu; the settings
are under `Settings > Swift Metadata Recover` (keys `swift_recover.*`); log
messages come from the `Swift Metadata Recover` logger.

## Features

### Finding the metadata

The plugin reads the Mach-O sections `__swift5_types`, `__swift5_types2`,
`__swift5_fieldmd`, `__swift5_protos`, `__swift5_proto` and `__swift5_assocty`
(also with a `SEG.` or `SEG,` prefix) and the ELF sections
`swift5_type_metadata`, `swift5_fieldmd`, `swift5_protocols`,
`swift5_protocol_conformances` and `swift5_assocty`. An ELF view without
section headers falls back to the `__start_swift5_*`/`__stop_swift5_*`
symbols. `__swift5_reflstr` and `__swift5_typeref` are reached through
relative pointers. Sections of Swift before 5 (`__swift3_*`, `__swift4_*`)
are reported as an unsupported format, and so are the PE/COFF sections
`.sw5*`: the commands say so instead of reporting that no metadata was found.

### Records

Context descriptors (module, extension, anonymous, protocol, opaque type,
struct, class, enum) are read with their parent chains. Field descriptors give
field names, `var`/`let`, enum cases with payload types and the `indirect`
flag, and superclasses. Protocol descriptors come with their associated type
names, and protocol conformance records cover all four type reference kinds,
direct and indirect protocol references, and retroactive and conditional
conformances. Associated type descriptors are read as well.

### Type names

Mangled type names are rendered here for a documented subset: symbolic
references (resolved to the recovered names, or to the imported symbol for an
indirect one), standard substitutions, `Sg` optionals, `y ... G` bound
generics with `[T]` and `[K : V]` sugar, the modules `s`, `So` and `SC`,
identifiers with `V`, `C`, `O` and `P`, `Any`, `AnyObject`, protocol
existentials, `()`, builtins, `weak`/`unowned` and `.Type`. Names without
symbolic references that are outside that subset go to Binary Ninja's own
Swift demangler (`$s<name>D`). Anything else, and every such name when that
demangler is not available, is shown in an escaped form such as
`Say{main.Point}G`. A name with symbolic references is never turned back
into mangled text, because that would shift the substitution indices that
follow it.

### Static metadata

One pass over the non-executable data finds the type metadata that points at
each nominal type descriptor. Struct and enum metadata must have the kind word
0x200 or 0x201 and a value witness table (in the binary, or a known builtin
one such as `$sBi64_WV`) that gives a size of at most 16 MiB, and a struct's
32-bit field offsets must increase and stay within that size. Class metadata is
read with the Objective-C interoperability layout on Mach-O and the native
layout on ELF. It must have an instance size of at most 16 MiB, an alignment
mask of the form 2^n - 1 that is at most 127, and a class object that reaches
the descriptor pointer and holds the field offset vector; its pointer-sized
field offsets must increase and stay within the instance size. When candidates
disagree, no layout is used and the report gives the type the reason
"ambiguous".

### Changes to the view

Records get names in swift-demangle's phrasing: `nominal type descriptor for
main.Point`, `type metadata accessor for main.Point` (as a function), `type
metadata for main.Point`, `value witness table for ...`, `module descriptor
main`, `protocol descriptor for main.Container`, `reflection metadata field
descriptor main.Point`, `protocol conformance descriptor for main.Point :
Swift.Equatable`, `protocol witness table for main.Point : Swift.Equatable` or
`protocol witness table pattern for ...`, and `reflection metadata associated
type descriptor main.Point : main.Container`. Every record and list gets a
`swift_*` record type, every relative pointer that was followed gets a data
reference, and each descriptor gets a `[swift-recover]` comment with the
type's declaration.

Existing user names and names from the binary are kept. Only automatic
placeholder names such as `sub_...`, `j_sub_...`, `data_...`, `byte_...`,
`word_...`, `dword_...`, `qword_...`, `unk_...`, `off_...`, `str_...` and
`jump_...` are replaced. Data the user typed differently is left alone, and
only `[swift-recover]` comment lines are replaced. A `swift_*` record type the
user changed since an earlier run is kept as it is.

### Binary Ninja types

A structure is made for each non-generic struct or class whose static
metadata holds its field offsets and size; the metadata must need no
runtime initialization, and a class must have no resilient superclass.

An enumeration is made for each native enum whose cases all lack payloads and
whose layout shows the native numbering: cases 0 to n-1 in the smallest tag,
with the unused tag values as extra inhabitants. A C-compatible `@objc` enum
stores its raw values, so it gets no enumeration.

Types are named with one qualified-name component, `module.Type` (control
characters and backticks replaced by `_`), the form Binary Ninja's Swift type
reconstruction uses for its own type names. Swift's fixed-width integers,
`Float`, `Double` and `Bool` get the matching fixed-width types. Strong,
optional and `unowned` class references, `AnyObject`, unsafe pointers and the
single reference of an `Array`, `Dictionary` or `Set` become pointers (to the
class's structure when one was made). A `weak` reference becomes `void*`,
because it holds a side table reference, not the object. Structs and enums made
here are used by name, and anything else becomes `uint8_t[]` of its span. Root
classes get `metadata` and `refCounts` header members; a subclass gets its
superclass as a `super` member.

Only empty placeholder structures, `void` typedefs and types this plugin
created earlier that nobody changed since are replaced. Each created type's
fingerprint (its width and members) is stored with the summary, and a type
that no longer matches it is kept.

### Report

The report gives summary counts, the changes made, Swift-like declarations
(struct, class, enum and protocol, with parent, superclass, fields with types
and offsets, cases, conformances and associated types) and, for each type
without a Binary Ninja type, the reason. It shows up to 2000 types with up to
256 fields, cases and typealiases each, up to 2000 entries of each other
section (protocols, conformances and associated types of other types, other
field descriptors with up to 256 records), and at most 200,000 lines and
32 MiB of declarations in all; a line says how many more there are. Save Type
Dump... writes all of them as plain text, and Save Type Dump (JSON)... writes
them as JSON. The report and the plain-text dump list up to 64 associated
types of a protocol.

### Malformed metadata

Every read is bounds checked, and counts, record sizes and name lengths
(padding included) are capped. A bad record becomes a warning and the rest is
still read. Inside the core, malformed metadata raises only `ParseError` or
`LimitError`; `tests/test_core_fuzz.py` (at least 2000 seeded mutations per
parser) and `tests/test_core_hostile.py` (hand-written hostile images) check
this. The fixed caps are:

| What | Cap |
|---|---|
| Parent chain of a context | 64 levels, with cycle detection |
| Mangled-name renderer | 256 stack entries, 64 levels, 4096 characters |
| Plain names kept, all records together | 64 Mi characters |
| Associated type names of a protocol | as many as it has requirements, at most 256 |
| Rendered extension names, all together | 64 MiB |

The total work is bounded too. Each mangled name and each plain name is read
once, and records that share a name share one copy. Each context is named once
per request, with a cap on naming it again. The type an extension extends is
rendered once (once per request when its name depends on where it is asked
from). Full names and imported symbol names are cut to a fixed length, and the
references of a shared mangled name are collected once. Field descriptors come
from one walk of the `fieldmd` sections: a pointer into the middle of one is
refused, and others are read within a record budget. A field descriptor that
several types point at is read, planned and listed once, and the static
metadata search reads each field offset vector once within an offset budget.
Every step polls Cancel by time.

## Installation

Install it from the Extension Manager (`Plugins > Manage Extensions`) once it
is listed there, or copy (or clone) this repository into the Binary Ninja user
plugin directory (`Plugins > Open Plugin Folder...`) and restart Binary Ninja.
It needs Binary Ninja build 10601 or later with Python 3 and no other packages.

## Usage

| Command | What it does |
|---|---|
| Plugins > Swift Metadata Recover > Recover Swift Types | Reads the metadata, applies names, record types, data references, comments and Binary Ninja types as the settings say, and shows the report. |
| Plugins > Swift Metadata Recover > Show Report (No Changes) | Shows the report without changing the view. |
| Plugins > Swift Metadata Recover > Save Type Dump... | Asks for a file and writes the declarations of every type there as plain text. |
| Plugins > Swift Metadata Recover > Save Type Dump (JSON)... | Asks for a file and writes every type (fields with types and offsets, cases, conformances, typealiases, layout, and the reason when no Binary Ninja type is made), protocol, conformance, associated type descriptor, other field descriptor and the warnings there as JSON. |

Notes:

- Every command runs as a background task with Cancel. The changes of Recover
  Swift Types are a single undo step, and cancelling while they are applied
  undoes them.
- The analysis is kept for the session, so a second command does not read the
  metadata again; a change to the segments or sections (a rebase) starts over.
- Recover Swift Types can be run again; what it replaces and what it keeps are
  described under [Changes to the view](#changes-to-the-view) and
  [Binary Ninja types](#binary-ninja-types).

## Settings

| Setting | Title | Default | Meaning |
|---|---|---|---|
| `swift_recover.nameRecords` | Name metadata records | true | Name descriptors, accessors, metadata, witness tables and the other records. |
| `swift_recover.typeRecords` | Type metadata records | true | Define the `swift_*` record types and type the records and lists with them. |
| `swift_recover.createTypes` | Create Swift types | true | Create structures and enumerations (named `module.Type`) for the types whose layout the binary states. |
| `swift_recover.addComments` | Comment type descriptors | true | Put each type's declaration in a `[swift-recover]` comment on its descriptor. |
| `swift_recover.addReferences` | Add data references | true | Add a data reference for every relative pointer that was followed. |
| `swift_recover.useDemangler` | Use the Swift demangler | true | Show names this plugin does not render through Binary Ninja's Swift demangler. |
| `swift_recover.showReport` | Show report | true | Show the report after Recover Swift Types (Show Report always shows it). |

### JSON type dump

Save Type Dump (JSON)... writes one object with `format`
(`swift-recover-types`), `version` (`1`), `object_format`, `pointer_size`,
`counts`, `types`, `protocols`, `conformances`, `associated_types`,
`other_field_descriptors`, `warnings` (at most 200 are kept) and `warning_count`
(all of them).
Addresses are hex strings, and the text is ASCII (other characters are
escaped). Like the plain-text dump it is not capped; a field descriptor that
several types point at lists its records once, and the other types name that
type in `fields_listed_with`. `swift_recover.core.report.type_dump_data`
returns the same data without Binary Ninja.

### Scripting

Recover Swift Types stores a summary in the view metadata under
`swift_recover.state` (`format` is `swift-recover` and `version` is `1`; treat
anything else as absent), including the names of the types it created and
their fingerprints:

```python
info = bv.query_metadata("swift_recover.state")
info["types"], info["types_created"], info["type_fingerprints"]
```

The analysis in `swift_recover.core` works without Binary Ninja on any
`MemoryImage` (regions of bytes at their addresses, with the section ranges
as `(name, start, end)`):

```python
from swift_recover.core.image import MemoryImage, Region
from swift_recover.core.recover import analyze
from swift_recover.core.report import type_dump
from swift_recover.core.sections import locate

image = MemoryImage([Region(text_start, text_bytes, executable=True, scan=False),
                     Region(data_start, data_bytes, writable=True)], ptrsize=8)
sections = locate([("__swift5_types", types_start, types_end),
                   ("__swift5_fieldmd", fieldmd_start, fieldmd_end)])
print(type_dump(analyze(image, sections, objc_interop=True)))
```

## Limitations

- Layouts are not computed. Generic types, types whose metadata is
  initialized at run time (resilient types, and structs that hold them, which
  is common with Foundation types on Apple platforms) and classes with a
  resilient superclass get no Binary Ninja type; the report says "layout needs
  runtime metadata initialization" or "generic type".
- Field offsets of a class with an Objective-C superclass are the values
  stored in the binary; the Objective-C runtime may move them when the
  superclass grows. The inherited part is shown as bytes.
- Enums with payload cases get no enumeration; their cases are listed.
- Only the fixed-size headers of descriptors are read: generic parameters,
  vtables, method descriptors and witness table entries are not named or
  analyzed, and Swift string literals are not handled.
- PE binaries (`.sw5*` sections) and Swift before 5 are not supported.
- On arm64e, pointers in the metadata are authenticated; metadata Binary Ninja
  does not show as plain addresses is not matched (the count of types
  without static metadata is in the report).
- Whether Binary Ninja's Swift demangler returns the text of a bare type
  mangling (`$s<name>D`) in the result's name or only in its type has not
  been checked against a Binary Ninja whose license allows the call; both are
  read.
- Whether the `module.Type` types take the place of the placeholder types
  that `analysis.swift.extractTypesFromMangledNames` creates has not been
  checked in Binary Ninja yet. Private, file-private and local types are
  named through their anonymous context (`main.(private).Secret`, where
  demanglers print `main.(Secret in _...)`), and types nested in an extension
  of another module's type are named after the extended type
  (`Swift.Int.Helper`), so their names differ from Binary Ninja's.
- The record layouts and the renderer are checked by the tests against
  synthetic images built from the Swift ABI documentation. No binary built
  by a Swift compiler has been analyzed yet: a comparison with
  `swift-reflection-dump` output and `MemoryLayout` sizes and offsets for
  compiled Mach-O and ELF samples has not been recorded. The opt-in sample
  test (`SWIFT_RECOVER_SAMPLES`) checks Mach-O samples' records only, because
  its loader does not apply chained fixups.
- Symbols are listed one window of the segments and sections at a time (so
  listing them can be cancelled); a symbol outside every segment and section
  is not seen.
- The changes are made inside one undo step that stays open while they are
  applied (the plan, the comments and the types are worked out before it
  opens). Edits made in the view while Recover Swift Types is applying them
  may join that step, and cancelling undoes them with it.

## Prior art

Reading the reflection metadata that the Swift compiler emits is well-trodden ground. The projects below worked it out and shared it long before this plugin existed. This plugin is a small, independent helper that brings part of that work into Binary Ninja, and the tools below do a great deal that it does not. Many thanks to their authors:

- [Swift Analyzer](https://github.com/FFRI/binja-swift-analyzer) by Koh M. Nakagawa (FFRI Security; Apache-2.0) is a Binary Ninja plugin built on its SwiftMetadataDump tool. It parses type metadata accessors and type metadata, analyzes protocol witness tables, identifies class methods, analyzes Swift strings, and visualizes protocol conformance and class inheritance.
- [Swift Demangler](https://github.com/saagarjha/binja-swift-demangler) by Saagar Jha (MIT license), [bn_swift_demangle](https://github.com/krakankrakan/bn_swift_demangle) by krakankrakan (MIT license) and [binja-swift-demangler](https://github.com/joaogodinho/binja-swift-demangler) by joaogodinho (MIT license) demangle Swift names in Binary Ninja.
- Binary Ninja's own Swift support, [workflow_swift](https://github.com/Vector35/binaryninja-api/tree/dev/plugins/workflow_swift) by Vector 35 (MIT license, in the Binary Ninja API repository), demangles Swift symbols and can type functions from their mangled names; reading the Swift metadata records is tracked in [Vector35/binaryninja-api#5608](https://github.com/Vector35/binaryninja-api/issues/5608). This plugin passes it the type names it does not render itself, and names its types in the one-component `module.Type` form that its type reconstruction uses.
- The Swift support in [Ghidra](https://github.com/NationalSecurityAgency/ghidra) (National Security Agency; Apache-2.0) and in [IDA Pro](https://hex-rays.com/ida-pro) by Hex-Rays (commercial) parses Swift metadata in those tools.
- These tools dump Swift types, fields and conformances from binaries:
  - [ipsw](https://github.com/blacktop/ipsw) and [go-macho](https://github.com/blacktop/go-macho) by blacktop (MIT license)
  - [MachOSwiftSection](https://github.com/MxIris-Reverse-Engineering/MachOSwiftSection) by MxIris-Reverse-Engineering (MIT license)
  - [SwiftDump](https://github.com/neil-wu/SwiftDump) and [FridaSwiftDump](https://github.com/neil-wu/FridaSwiftDump) by neilwu (MIT license)
  - [dsdump](https://github.com/DerekSelander/dsdump) by Derek Selander (archived; its repository states no license)
  - `swift-reflection-dump` from the [Swift project](https://github.com/swiftlang/swift) (Apache-2.0 with Runtime Library Exception)
- [blint](https://github.com/owasp-dep-scan/blint) by OWASP dep-scan (MIT license) and [umbrellaPY](https://github.com/MatrixEditor/umbrellaPY) by MatrixEditor (Apache-2.0) read Swift metadata in Python.
- Scott Knight's 2019 article ["Swift Metadata"](https://knight.sc/reverse%20engineering/2019/07/17/swift-metadata.html) walks through the records this plugin reads.

No code from these projects is used. This implementation follows the public Swift ABI documentation (`docs/ABI/TypeMetadata.rst` and `docs/ABI/Mangling.rst`) and the record layouts published in the Swift repository. This plugin is not affiliated with or endorsed by any of these projects, their authors, FFRI Security, Vector 35, the National Security Agency, Hex-Rays or Apple.

## Development

The core in `swift_recover/core/` uses only the Python standard library. The
tests replace Binary Ninja with a stand-in for its Python API
(`tests/fake_binaryninja`), so no Binary Ninja installation is needed:

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

The repository ships no binaries or test data: `tests/swiftfixtures.py` builds
every Swift image the tests read in memory (Mach-O and ELF section names,
64-bit and 32-bit, little and big endian, Objective-C interop and native
class layouts). Tests that need something outside the repository are skipped
unless an environment variable turns them on:

| Variable | Effect |
|---|---|
| `SWIFT_RECOVER_SAMPLES` | A directory: analyzes every ELF and Mach-O file below it (with `tests/realbin.py`) and compares it with a `<file>.expected.json` next to it when there is one. |
| `SWIFT_RECOVER_PERF` | `1`: turns on every CPU-time bound in `tests/test_core_fuzz.py`, `tests/test_core_hostile.py` and `tests/test_core_structs.py`, and the analysis of a synthetic image of 50,000 types under a time limit in `tests/test_real_binaries.py`; all of them are off by default because they depend on the machine (the functional checks of those tests always run). |
| `BN_PYTHON_API` | Binary Ninja's `python` directory: the API conformance test compares the stand-in with its sources (the usual install locations are tried without it). |

## License

Third-party material and credits, with thanks:

- The standard substitution tables in `swift_recover/core/mangled.py` and the
  record layouts the parsers read repeat facts of the Swift ABI documentation
  and headers ([swiftlang/swift](https://github.com/swiftlang/swift),
  Apache-2.0 with Runtime Library Exception); no code or text of the Swift
  project is included.
- `.github/workflows/release.yml` is the release workflow of
  [Vector35/sample_plugin](https://github.com/Vector35/sample_plugin) (MIT
  license), copied unmodified as its header invites; its notice is in
  `.github/PROVENANCE.md`.
- The stand-in in `tests/fake_binaryninja/` was written for these tests and
  contains no code of Binary Ninja, but it repeats names, signatures and
  enumeration values of the Binary Ninja Python API
  ([Vector35/binaryninja-api](https://github.com/Vector35/binaryninja-api), MIT
  license, Copyright (c) 2015-2026 Vector 35 Inc); its notice is in
  `tests/fake_binaryninja/PROVENANCE.md`.

MIT, see [LICENSE](LICENSE).
