"""What loom-serve keeps resident for a BUILT package, read from the package itself (its programs and model.json.lock).

build.py --sizing-json records the same quantities while it generates a package; this module derives them from the
generated files, so a package this checkout's kit cannot regenerate (a hand-extended kit, a custom architecture) is
sized from what it actually allocates:
  program_scratch   the largest command program's scratch (buffer.alloca<global>) in llm.loom at a prefill-sized call
  storage_bytes     the allocations @llm_storage (storage.loom) requests for a pool, a row count and drafting on
                    (KV planes over the pool, the drafter's K/V, recurrent slots, rings, tables, the residual rows)
  package_sizing    the build.py --sizing-json fields for the package's default preset
"""
import json
import os
import re

KERNEL_CONTEXT, KERNEL_POOL = 262144, 1048576   # KERNEL_POOL: the pool the workspace probe (program_scratch) folds with
_OPS = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y, "scale": lambda x, y: x * y,
        "div": lambda x, y: x // y, "rem": lambda x, y: x % y, "min": min, "max": max,
        "uge": lambda x, y: x >= y, "ugt": lambda x, y: x > y, "ult": lambda x, y: x < y, "ule": lambda x, y: x <= y,
        "eq": lambda x, y: x == y, "ne": lambda x, y: x != y}


def program_scratch(path, tokens, spans):
    """Bytes of scratch (buffer.alloca<global>) of the largest command program in an llm.loom, for an invocation of
    `tokens` tokens in `spans` spans. loom-serve charges the largest program's workspace against --memory_bytes at
    every admission, next to the weights and the request's KV pages. Allocations whose size this can't fold count 0."""
    config = {"tokens": tokens, "spans": spans, "epoch_tokens": tokens, "epoch_spans": spans, "width": 8,
              "context": KERNEL_CONTEXT, "pool": KERNEL_POOL}
    expr = re.compile(r"\s+(%\w+) = (?:config\.get @llm\.(\w+)|(?:index|scalar)\.constant (-?\d+) "
                      r"|index\.(?:cmp )?(\w+),? (%\w+), (%\w+) |scf\.select (%\w+), (%\w+), (%\w+) "
                      r"|buffer\.alloca<global> align\(\d+\) (%\w+) )")
    best, total, env = 0, None, {}
    v = env.get
    for line in open(path):
        if line.startswith("command.def"):
            total = 0
            env.clear()
        elif line.startswith("}"):
            best, total = max(best, total or 0), None
        elif total is not None and (m := expr.match(line)):
            ssa, key, const, op, x, y, c, xt, xf, size = m.groups()
            if key:
                env[ssa] = config.get(key)
            elif const:
                env[ssa] = int(const)
            elif op:
                try:
                    env[ssa] = int(_OPS[op](v(x), v(y)))
                except (KeyError, TypeError, ZeroDivisionError):
                    env[ssa] = None
            elif c:
                env[ssa] = (v(xt) if v(c) else v(xf)) if v(c) is not None else max(v(xt) or 0, v(xf) or 0)
            else:
                total += v(size) or 0
    return max(best, total or 0)


_SCALAR = {"muli": lambda x, y: x * y, "addi": lambda x, y: x + y, "subi": lambda x, y: x - y,
           "divui": lambda x, y: x // y, "divsi": lambda x, y: int(x / y), "remui": lambda x, y: x % y,
           "maxui": max, "maxsi": max, "minui": min, "minsi": min, "andi": lambda x, y: x & y, "ori": lambda x, y: x | y}
_CMP = {"eq": lambda x, y: x == y, "ne": lambda x, y: x != y, "ult": lambda x, y: x < y, "ule": lambda x, y: x <= y,
        "ugt": lambda x, y: x > y, "uge": lambda x, y: x >= y, "slt": lambda x, y: x < y, "sle": lambda x, y: x <= y,
        "sgt": lambda x, y: x > y, "sge": lambda x, y: x >= y}


def storage_allocations(path, *, maximum, span_capacity, context, pool, rows, pins=0, drafting=1, config=None):
    """{allocation index: bytes} that @llm_storage in a storage.loom requests for these arguments (the SDK's storage ABI:
    @llm_storage(%maximum, %span_capacity, %context, %pool, %rows, %pins, %drafting) records each allocation with
    @allocation(%records, %slot, %bytes, %clear)). Straight-line scalar code is evaluated; an scf.if body runs when its
    condition is known (config keys default to false, as llm.logits does), a loop body is not evaluated."""
    text = open(path, encoding="utf-8").read()
    m = re.search(r"^func\.def public @llm_storage\(([^)]*)\)[^\n]*\{\n(.*?)^\}", text, re.M | re.S)
    if not m:
        raise ValueError(f"{path}: no @llm_storage")
    args = dict(maximum=maximum, span_capacity=span_capacity, context=context, pool=pool, rows=rows, pins=pins, drafting=drafting)
    env = {}
    for name in re.findall(r"%(\w+):", m.group(1)):
        if name not in args:
            raise ValueError(f"{path}: unknown @llm_storage argument %{name}")
        env["%" + name] = args[name]
    config = config or {}
    allocations, blocks = {}, []   # the open regions: [condition, in the else branch] of an scf.if, None for a loop or other region
    active = lambda: all(b is not None and b[0] is not None and b[0] != b[1] for b in blocks)
    v = env.get
    for raw in m.group(2).splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("} else {"):
            if blocks and blocks[-1] is not None:
                blocks[-1][1] = True
            continue
        if line.startswith("}"):
            if blocks:
                blocks.pop()
            continue
        if line.endswith("{"):
            c = re.match(r"(?:%[\w, %]+ = )?scf\.if (%\w+)", line)
            cond = v(c.group(1)) if c and active() else None
            blocks.append([None if cond is None else bool(cond), False] if c else None)
            continue
        if not active():
            continue
        a = re.match(r"(%\w+) = (?:scalar|index)\.constant (-?\d+)", line)
        if a:
            env[a.group(1)] = int(a.group(2)); continue
        a = re.match(r"(%\w+) = config\.get @([\w.]+)", line)
        if a:
            env[a.group(1)] = config.get(a.group(2), False); continue
        a = re.match(r"(%\w+) = scalar\.(\w+) (%\w+), (%\w+) :", line)
        if a and a.group(2) in _SCALAR:
            x, y = v(a.group(3)), v(a.group(4))
            env[a.group(1)] = None if x is None or y is None else _SCALAR[a.group(2)](x, y); continue
        a = re.match(r"(%\w+) = (?:scalar|index)\.cmpi? (\w+), (%\w+), (%\w+) :", line)
        if a:
            x, y = v(a.group(3)), v(a.group(4))
            env[a.group(1)] = None if x is None or y is None else _CMP[a.group(2)](x, y); continue
        a = re.match(r"(%\w+) = scf\.select (%\w+), (%\w+), (%\w+) :", line)
        if a:
            c = v(a.group(2))
            env[a.group(1)] = None if c is None else v(a.group(3) if c else a.group(4)); continue
        a = re.match(r"(%\w+) = (?:scalar|index)\.(?:assume|cast) (%\w+)", line)
        if a:
            env[a.group(1)] = v(a.group(2)); continue
        a = re.match(r"func\.call @allocation\(%\w+, (%\w+), (%\w+), (%\w+)\)", line)
        if a and v(a.group(1)) is not None:
            allocations[v(a.group(1))] = v(a.group(2))
    if any(b is None for b in allocations.values()):
        raise ValueError(f"{path}: an allocation's size could not be evaluated")
    return allocations


def _preset_files(model, pkg):
    """(storage.loom, llm.loom) of the package's default preset's program set."""
    preset = next(iter(model["presets"].values()))
    programs = model["programs"][preset["programs"]]
    # an entry is a path, or {"path": served path, "origin": where the package keeps the file} (origin "@document/..." = the path)
    local = lambda p: p if isinstance(p, str) else (p["origin"] if p.get("origin") and not p["origin"].startswith("@") else p["path"])
    paths = [local(p) for p in programs.get("inputs", []) + programs.get("libraries", [])]
    find = lambda name: next(os.path.join(pkg, p) for p in paths if os.path.basename(p) == name)
    return preset, find("storage.loom"), find("llm.loom")


def package_sizing(pkg, prefill=None, rows=None):
    """build.py --sizing-json's fields for a built package's default preset (prefill and rows default to the preset's),
    read from the package: weights from model.json.lock (every parameter file of the preset's variant; mmproj_bytes =
    the vision files), scratch from llm.loom, recurrent_bytes = the storage the pool does not scale (recurrent slots of
    2 x rows resident rows, as build.py counts forks, plus the rings, tables and residual rows), kv_bytes_per_position =
    what one more pool position adds (the target's KV planes and the drafter's K/V)."""
    model = json.load(open(os.path.join(pkg, "model.json"), encoding="utf-8"))
    lock = json.load(open(os.path.join(pkg, "model.json.lock"), encoding="utf-8"))
    cfg = json.load(open(os.path.join(pkg, "llm_config.json"), encoding="utf-8"))
    preset, storage, llm = _preset_files(model, pkg)
    ex = preset["execution"]
    prefill, rows = prefill or ex["prefill_capacity"], rows or ex["rows"]
    sizes = {f["origin"]: f["size"] for f in lock["files"]}
    weights = mmproj = 0
    for service in model["variants"][preset["variant"]]["services"].values():
        for role, param in service.get("parameters", {}).items():
            for f in param.get("files", []):
                weights += sizes[f["origin"]]
                mmproj += sizes[f["origin"]] if role == "vision" else 0
    native = cfg.get("context_length") or ex["context_capacity"]
    common = dict(maximum=prefill, span_capacity=prefill, context=min(native, KERNEL_CONTEXT), rows=2 * rows,
                  drafting=1 if ex.get("draft_depth", 1) else 0)
    step = 1 << 20
    small, large = (sum(storage_allocations(storage, pool=p, **common).values()) for p in (0, step))
    if (large - small) % step:
        raise ValueError(f"{storage}: the pool's bytes are not linear in its positions")
    return {"weights_bytes": weights, "workspace_bytes": program_scratch(llm, prefill, rows) + 3 * 2**30,
            "scratch_bytes": program_scratch(llm, prefill, rows), "recurrent_bytes": small, "mmproj_bytes": mmproj,
            "kv_bytes_per_position": (large - small) // step, "context": ex["context_capacity"], "native_context": native,
            "pool": ex["context_capacity"], "rows": rows, "draft": (cfg.get("draft") or {}).get("kind"), "source": "package"}
