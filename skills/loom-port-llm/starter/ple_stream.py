"""Experimental (PLE_STREAM=1): read Gemma-3n/4 per-layer-embedding rows from the checkpoint file each epoch
instead of binding the resident per_layer_token_embd table (hrx-loom >= 0.3.0: parameters.file +
experimental.hal.file read_indirect).

Per epoch the controller runs a small request stage (one 64-byte linear HAL file record per token slot: the
token's whole PLE row, every layer), reads those rows from the GGUF into a staging region of the residual
allocation, joins the read, then runs the unchanged target stage, whose g_ple_prep reads the staged row of its
token slot instead of the table row of its token id. The table is never bound, so it is never made resident.

Staging region: residual bytes [tp * hidden * 4, tp * hidden * 4 + t * row) where t is the stage's token count and
tp is t rounded up to 64 (the largest residual extent a stage uses); the residual allocation grows by
maximum * row + 64 * hidden * 4. Request records live in a cached-host root declared at preparation
(u64 count at 0, records at 64). The controller moves to the explicit HAL ownership contract (ptr<@HalBuffer>),
which read_indirect requires; the text service stays at ABI version 1.

usage: ple_stream.py PACKAGE   (patches PACKAGE/program in place; build.py calls it when PLE_STREAM=1)
"""
import re
import sys
from pathlib import Path

TABLE_AT = 1688     # control state: [1688, 1944) request stage per packing shape (i16)
CONTROL_AT = 1676   # control state: [1664, 1676) draft view; then first request stage, checkpoint source, request root


def sub1(text, old, new, what):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"ple_stream: {what}: expected one match, found {n}")
    return text.replace(old, new)


def patch_llm(llm, hidden_bytes):
    m = re.search(r'kernel\.def export\("g_ple_prep"\) @g_ple_prep\(%tokens: index\) \{.*?\n  kernel\.return\n\}\n', llm, re.S)
    if not m:
        raise SystemExit("ple_stream: no g_ple_prep kernel (not a PLE model?)")
    prep = m.group(0)
    launch = re.search(r'\} launch\((.*?)\) \{\n', prep).group(1)
    vision = "%meta: buffer" in launch
    row = int(re.search(r'%row_bytes = index\.constant (\d+) : offset', prep).group(1))
    # the token id resolution (vision placeholders, clamping) is copied verbatim into the request kernel
    ids = prep[prep.index("  %ids_view = buffer.view"):prep.index("  %id = index.cast %bounded : i32 to index\n")]
    ids += "  %id = index.cast %bounded : i32 to index\n"
    stage_base = (f"  %pt_a = index.add %tokens, %c63s : index\n  %pt_b = index.div %pt_a, %c64s : index\n"
                  f"  %pt = index.mul %pt_b, %c64s : index\n  %hid_bytes = index.constant {hidden_bytes} : offset\n"
                  f"  %stage_base = index.scale %pt, %hid_bytes : index, offset -> offset\n")
    consts = "  %c63s = index.constant 63 : index\n  %c64s = index.constant 64 : index\n"
    new_prep = sub1(prep, "  %row_origin = index.scale %id, %row_bytes : index, offset -> offset\n",
                    consts + stage_base + "  %slot_origin = index.scale %token, %row_bytes : index, offset -> offset\n"
                    "  %row_origin = index.add %stage_base, %slot_origin : offset\n", "g_ple_prep row origin")
    meta_arg = ", %meta: buffer" if vision else ""
    req = f'''
kernel.def export("g_ple_req") @g_ple_req(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%tokens_arg: index, %ids: buffer{meta_arg}, %req: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
{consts}{ids}  %row_bytes = index.constant {row} : offset
{stage_base}  %file_off = index.scale %id, %row_bytes : index, offset -> offset
  %slot_off = index.scale %token, %row_bytes : index, offset -> offset
  %buf_off = index.add %stage_base, %slot_off : offset
  %w0 = index.cast %file_off : offset to i64
  %w1 = index.cast %buf_off : offset to i64
  %w2 = scalar.constant {row} : i64
  %lead = index.cmp eq, %lane, %c0 : index
  scf.if %lead {{
    %rec_at = index.constant 64 : offset
    %recs = buffer.view %req[%rec_at] : buffer -> view<[%tokens]x8xi64>
    view.store %w0, %recs[%token, 0] : i64, view<[%tokens]x8xi64>
    view.store %w1, %recs[%token, 1] : i64, view<[%tokens]x8xi64>
    view.store %w2, %recs[%token, 2] : i64, view<[%tokens]x8xi64>
    %first = index.cmp eq, %token, %c0 : index
    scf.if %first {{
      %count_view = buffer.view %req[%zero] : buffer -> view<1xi64>
      %count = index.cast %tokens : index to i64
      view.store %count, %count_view[0] : i64, view<1xi64>
    }}
  }}
  kernel.return
}}
'''
    llm = llm.replace(prep, new_prep + req)
    # the target stages: no table binding; g_ple_prep reads the residual's staging region
    tab = re.findall(r'  %ple_table = command\.parameter %weights, "per_layer_token_embd\.weight" : (view<\d+xi8>)\n', llm)
    if not tab:
        raise SystemExit("ple_stream: no per_layer_token_embd binding")
    vt = tab[0]
    llm = re.sub(r'  %ple_table = command\.parameter %weights, "per_layer_token_embd\.weight" : view<\d+xi8>\n', "", llm)
    n = llm.count("%ple_table, %pp, %ple_norm, %ple) : [index](index, buffer, buffer, " + vt)
    llm = llm.replace("%ple_table, %pp, %ple_norm, %ple) : [index](index, buffer, buffer, " + vt,
                      "%h, %pp, %ple_norm, %ple) : [index](index, buffer, buffer, buffer")
    if not vision:
        n += llm.count("%ple_table, %pp, %ple_norm, %ple) : [index](index, buffer, " + vt)
        llm = llm.replace("%ple_table, %pp, %ple_norm, %ple) : [index](index, buffer, " + vt,
                          "%h, %pp, %ple_norm, %ple) : [index](index, buffer, buffer")
    if n < 1 or "%ple_table" in llm:
        raise SystemExit(f"ple_stream: g_ple_prep launches not rewritten ({n})")
    mid = ", %metadata" if vision else ""
    mty = ", buffer" if vision else ""
    llm += f'''
// PLE_STREAM: the epoch's file-read requests (one record per token slot), consumed by experimental.hal.file read_indirect.
command.def public target(@device) @llm_ple_requests() launch(%metadata: buffer, %tokens: buffer, %requests: buffer) {{
  %t = config.get @llm.tokens : index
  kernel.launch @g_ple_req[%t](%t, %tokens{mid}, %requests) : [index](index, buffer{mty}, buffer)
  command.return
}}
'''
    return llm, row


def patch_storage(storage, row):
    old = "  %residual_bytes = scalar.muli %maximum, %hidden_row : i64\n"
    new = (f"  %ple_row_bytes = scalar.constant {row} : i64\n  %ple_slack_rows = scalar.constant 64 : i64\n"
           "  %staged_row = scalar.addi %hidden_row, %ple_row_bytes : i64\n"
           "  %residual_main = scalar.muli %maximum, %staged_row : i64\n"
           "  %residual_slack = scalar.muli %ple_slack_rows, %hidden_row : i64\n"
           "  %residual_bytes = scalar.addi %residual_main, %residual_slack : i64\n")
    hidden = int(re.search(r"%hidden_row = scalar\.constant (\d+) : i64", storage).group(1))
    return sub1(storage, old, new, "residual size"), hidden


def patch_prepare(prep):
    prep = sub1(prep, 'func.decl import("prepare") @source_scope(%scope: buffer) -> (i32)\n',
                'func.decl import("prepare") @source_scope(%scope: buffer) -> (i32)\n\n'
                'func.decl import("prepare", "host_storage") @ple_declare_requests(%bytes: i64, %alignment: i64) -> (i32)\n\n'
                '// "llm_ple_requests"\nglobal.rodata.def @ple_root = bytes("' + b"llm_ple_requests".hex() + '")\n',
                "prepare imports")
    old = "  %smaller = scalar.cmpi ult, %maximum, %prefill : i64\n"
    new = f'''  // PLE_STREAM: one request stage per packing shape (its stage id in the i16 table at TABLE_AT), the request root
  // (u64 count, then 64-byte records from byte 64), and the checkpoint source for parameters.file.
  %ple_root = global.load @ple_root : buffer
  %ple_table_at = index.constant {TABLE_AT} : offset
  %ple_stages = buffer.view %state[%ple_table_at] : buffer -> view<128xi16>
  %ple_first = scf.for %i = [%c0 to %count step %c1](%pf = %c0_i32 : i32) -> (i32) {{
    %tokens = view.load %shape_view[%i, 0] : view<[%count]x2xi64> -> i64
    %tag = index.cast %i : index to i64
    %rstage = func.call @stage(%ple_root, %tag) : (buffer, i64) -> (i32)
    func.call @config_i64(%rstage, %tokens_key, %tokens) : (i32, buffer, i64)
    %rstage16 = scalar.trunci %rstage : i32 to i16
    view.store %rstage16, %ple_stages[%i] : i16, view<128xi16>
    scf.yield %pf : i32
  }}
  %ple_record = scalar.constant 64 : i64
  %ple_records = scalar.muli %maximum, %ple_record : i64
  %ple_bytes = scalar.addi %ple_records, %ple_record : i64
  %ple_ordinal = func.call @ple_declare_requests(%ple_bytes, %ple_record) : (i64, i64) -> (i32)
  %ple_at = index.constant {CONTROL_AT} : offset
  %ple_view = buffer.view %state[%ple_at] : buffer -> view<3xi32>
  view.store %ple_first, %ple_view[0] : i32, view<3xi32>
  view.store %checkpoint, %ple_view[1] : i32, view<3xi32>
  view.store %ple_ordinal, %ple_view[2] : i32, view<3xi32>
'''
    return sub1(prep, old, new + old, "prepare request stages")


DECLS = '''type.decl import("hal", "buffer") @HalBuffer

type.decl import("hal", "fence") @HalFence

type.decl import("hal", "file") @HalFile

'''


def explicit_hal(text):
    """The explicit ownership contract: serving and runner HAL arguments are borrowed ptr<@HalBuffer>."""
    return DECLS + text.replace("hal.buffer", "ptr<@HalBuffer>")


def patch_control(control):
    control = explicit_hal(control)
    control = sub1(control, 'func.decl import("runner") @execute_5(',
                   'func.decl import("runner") @execute_3(%stage: i32, %b0: ptr<@HalBuffer>, %b1: ptr<@HalBuffer>, %b2: ptr<@HalBuffer>) -> (i64)\n\n'
                   'func.decl import("runner", "fence") @ple_fence(%work: i64) -> (ref<@HalFence>)\n\n'
                   'func.decl import("runner", "join") @ple_join(%ready: ptr<@HalFence>)\n\n'
                   'func.decl import("storage", "buffer") @ple_request_storage(%ordinal: i32) -> (ref<@HalBuffer>)\n\n'
                   'func.decl import("parameters", "file") @ple_parameter_file(%source: i32, %key: buffer) -> (ref<@HalFile>, i64, i64)\n\n'
                   'func.decl import("experimental.hal.file", "read_indirect") @ple_read_indirect(%files: view<1xptr<@HalFile>> {access = read}, %file_windows: view<2xi64> {access = read}, %buffers: view<1xptr<@HalBuffer>> {access = read}, %buffer_windows: view<2xi64> {access = read}, %wait: ptr<@HalFence>, %records: ptr<@HalBuffer>, %records_offset: i64, %records_length: i64, %count: ptr<@HalBuffer>, %count_offset: i64) -> (ref<@HalFence>)\n\n'
                   'func.decl import("runner") @execute_5(', "control imports")
    m = re.search(r"func\.def public @epoch\(.*?\n  %target = scf\.if %verify -> \(i64\) \{\n", control, re.S)
    if not m:
        raise SystemExit("ple_stream: no @epoch target dispatch")
    anchor = "  %target = scf.if %verify -> (i64) {\n"
    read = f'''  // PLE_STREAM: request records for this epoch's token slots (after the proposal wrote the draft ids), then one
  // finite file read of every slot's PLE row into the residual staging region, joined before the target stage.
  %ple_at = index.constant {CONTROL_AT} : offset
  %ple_view = buffer.view %control_state[%ple_at] : buffer -> view<3xi32>
  %ple_first = view.load %ple_view[0] : view<3xi32> -> i32
  %ple_source = view.load %ple_view[1] : view<3xi32> -> i32
  %ple_ordinal = view.load %ple_view[2] : view<3xi32> -> i32
  %ple_table_at = index.constant {TABLE_AT} : offset
  %ple_stages = buffer.view %control_state[%ple_table_at] : buffer -> view<128xi16>
  %ple_stage16 = view.load %ple_stages[%shape_index] : view<128xi16> -> i16
  %ple_stage = scalar.extui %ple_stage16 : i16 to i32
  %ple_requests = func.call @ple_request_storage(%ple_ordinal) : (i32) -> (ref<@HalBuffer>)
  %ple_req = ref.borrow %ple_requests : ref<@HalBuffer> -> ptr<@HalBuffer>
  %ple_work = func.call @execute_3(%ple_stage, %metadata, %tokens, %ple_req) : (i32, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>) -> (i64)
  %ple_produced = func.call @ple_fence(%ple_work) : (i64) -> (ref<@HalFence>)
  %ple_wait = ref.borrow %ple_produced : ref<@HalFence> -> ptr<@HalFence>
  %ple_key = buffer.constant utf8("per_layer_token_embd.weight") : buffer
  %ple_file, %ple_file_offset, %ple_file_length = func.call @ple_parameter_file(%ple_source, %ple_key) : (i32, buffer) -> (ref<@HalFile>, i64, i64)
  %ple_file_ptr = ref.borrow %ple_file : ref<@HalFile> -> ptr<@HalFile>
  %ple_files = view.alloca<private> : view<1xptr<@HalFile>>
  %ple_file_windows = view.alloca<private> : view<2xi64>
  %ple_buffers = view.alloca<private> : view<1xptr<@HalBuffer>>
  %ple_buffer_windows = view.alloca<private> : view<2xi64>
  view.store %ple_file_ptr, %ple_files[0] : ptr<@HalFile>, view<1xptr<@HalFile>>
  view.store %ple_file_offset, %ple_file_windows[0] : i64, view<2xi64>
  view.store %ple_file_length, %ple_file_windows[1] : i64, view<2xi64>
  view.store %residual, %ple_buffers[0] : ptr<@HalBuffer>, view<1xptr<@HalBuffer>>
  %ple_c0 = scalar.constant 0 : i64
  %ple_rest = scalar.constant -1 : i64
  view.store %ple_c0, %ple_buffer_windows[0] : i64, view<2xi64>
  view.store %ple_rest, %ple_buffer_windows[1] : i64, view<2xi64>
  %ple_layout_at = index.constant 88 : offset
  %ple_layout = buffer.view %control_state[%ple_layout_at] : buffer -> view<5xi64>
  %ple_maximum = view.load %ple_layout[0] : view<5xi64> -> i64
  %ple_record = scalar.constant 64 : i64
  %ple_records_length = scalar.muli %ple_maximum, %ple_record : i64
  %ple_ready = func.call @ple_read_indirect(%ple_files, %ple_file_windows, %ple_buffers, %ple_buffer_windows, %ple_wait, %ple_req, %ple_record, %ple_records_length, %ple_req, %ple_c0) : (view<1xptr<@HalFile>>, view<2xi64>, view<1xptr<@HalBuffer>>, view<2xi64>, ptr<@HalFence>, ptr<@HalBuffer>, i64, i64, ptr<@HalBuffer>, i64) -> (ref<@HalFence>)
  ref.release %ple_produced : ref<@HalFence>
  ref.release %ple_file : ref<@HalFile>
  ref.release %ple_requests : ref<@HalBuffer>
  %ple_ready_ptr = ref.borrow %ple_ready : ref<@HalFence> -> ptr<@HalFence>
  func.call @ple_join(%ple_ready_ptr) : (ptr<@HalFence>)
  ref.release %ple_ready : ref<@HalFence>
'''
    start = m.end() - len(anchor)
    return control[:start] + read + control[start:]


def main(pkg):
    p = Path(pkg) / "program"
    storage = (p / "storage.loom").read_text()
    storage, hidden = patch_storage(storage, 0)   # row filled below
    llm, row = patch_llm((p / "llm.loom").read_text(), hidden)
    storage, _ = patch_storage((p / "storage.loom").read_text(), row)
    (p / "llm.loom").write_text(llm)
    (p / "storage.loom").write_text(storage)
    (p / "prepare.loom").write_text(patch_prepare((p / "prepare.loom").read_text()))
    (p / "control.loom").write_text(patch_control((p / "control.loom").read_text()))
    for name in ("service.loom", "vision_control.loom"):
        f = p / name
        if f.exists():
            f.write_text(explicit_hal(f.read_text()))
    print(f"ple_stream: per_layer_token_embd rows ({row} B/token) read per epoch with parameters.file + read_indirect")


if __name__ == "__main__":
    main(sys.argv[1])
