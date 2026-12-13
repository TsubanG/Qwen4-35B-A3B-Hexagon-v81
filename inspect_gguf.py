import struct, os

def read_str(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', errors='replace')

def read_val(f, t):
    if t in (0, 1, 7): return struct.unpack('<B' if t==0 else '<b' if t==1 else '<?', f.read(1))[0]
    if t in (2, 3): return struct.unpack('<H' if t==2 else '<h', f.read(2))[0]
    if t in (4, 5, 6): return struct.unpack('<I' if t==4 else '<i' if t==5 else '<f', f.read(4))[0]
    if t in (10, 11, 12): return struct.unpack('<Q' if t==10 else '<q' if t==11 else '<d', f.read(8))[0]
    if t == 8: return read_str(f)
    if t == 9:
        et, ln = struct.unpack('<IQ', f.read(12))
        if ln > 32:
            # skip large arrays cleanly for scalar types, or read all
            return [read_val(f, et) for _ in range(ln)]
        return [read_val(f, et) for _ in range(ln)]
    raise ValueError(f"Unknown type {t}")

def inspect_gguf(path):
    print("=== GGUF:", os.path.basename(path), "===")
    with open(path, 'rb') as f:
        magic = f.read(4)
        ver, n_tensors, n_kv = struct.unpack('<IQQ', f.read(20))
        print(f"magic={magic} ver={ver} n_tensors={n_tensors} n_kv={n_kv}")
        for _ in range(n_kv):
            k = read_str(f)
            t = struct.unpack('<I', f.read(4))[0]
            v = read_val(f, t)
            if isinstance(v, list) and len(v) > 8:
                print(f"  {k} = <list len={len(v)}, head={v[:4]}>")
            elif isinstance(v, str) and len(v) > 100:
                print(f"  {k} = <str len={len(v)}>")
            else:
                print(f"  {k} = {v}")
        names = []
        for _ in range(min(n_tensors, 2000)):
            tn = read_str(f)
            nd = struct.unpack('<I', f.read(4))[0]
            dims = struct.unpack(f'<{nd}Q', f.read(8*nd))
            tt, off = struct.unpack('<IQ', f.read(12))
            names.append((tn, dims, tt))
        print(f"sample tensors (total={len(names)}):")
        for tn, dims, tt in names[:10]:
            print(f"  {tn} {dims} type={tt}")
        for tn, dims, tt in names:
            if any(x in tn for x in ['per_layer', 'blk.40', 'mtp', 'engram', 'indexer']):
                print(f"  [KEY] {tn} {dims} type={tt}")

import sys

base = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "qwen4-hmx")
inspect_gguf(os.path.join(base, "dflash2-Qwen4-35B-A3B-Q8_0.gguf"))
inspect_gguf(os.path.join(base, "Qwen4-35B-A3B-Full40-HMX-Compact-00001-of-00002.gguf"))