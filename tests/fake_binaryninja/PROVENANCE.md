# Provenance: the stand-in Binary Ninja API

`binaryninja/__init__.py` in this directory is a small stand-in for the parts of
the Binary Ninja Python API that Swift Metadata Recover calls, so that the
tests run without Binary Ninja. It is used by the tests only and is not part of
the plugin.

* Implementation: written for this repository (MIT, see `LICENSE` at the
  repository root). No code, messages or documentation of Binary Ninja or of
  its API are copied; every class and function here only records what the
  tests need.
* Interface facts: to behave like the real API, the stand-in repeats names,
  signatures and enumeration values of the public Binary Ninja Python API (for
  example `SegmentFlag`, `SymbolType`, `TypeClass`, `PluginCommand`, `Settings`,
  `BackgroundTaskThread`, `StructureBuilder`, `EnumerationBuilder`, `Demangler`
  and the `BinaryView` methods the plugin calls). That API is published by Vector 35 Inc at
  https://github.com/Vector35/binaryninja-api under the MIT License,
  reproduced below. With thanks to Vector 35 for publishing it.
* Behavior modeled after the real API: `StructureBuilder.add_member_at_offset`
  replaces the members a new member overlaps (`overwrite_existing`, the
  default) and grows the width when a member ends past it;
  `EnumerationBuilder.append` and `Type.int` do not check values or widths;
  a `BackgroundTask` is listed in `RUNNING_TASKS` from the moment it is made
  until `finish()`, as Binary Ninja lists it in the status bar.
  `BackgroundTaskThread.start()` runs `run()` at once (no thread) so the tests
  can inspect the outcome.
* Checked by: `tests/test_api_conformance.py`, which parses (never imports) the
  Python sources of a local Binary Ninja installation and compares them with
  this stand-in. It is skipped when no installation is found.
* Generator: none; the file is maintained by hand.

Swift Metadata Recover is not affiliated with or endorsed by Vector 35.

## Binary Ninja API license

```
Copyright (c) 2015-2026 Vector 35 Inc

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to
deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
IN THE SOFTWARE.
```
