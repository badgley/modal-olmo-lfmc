def extract_tasks(tar, n, dest):
    "Unpack the first `n` tasks, without sentinel1"
    found = {}
    with tarfile.open(tar) as t:
        for m in t:
            hit = re.match(r'(.*/spatial_split/task_[^/]+)', m.name)
            if not hit: continue
            if hit[1] not in found and len(found) == n: break
            found[hit[1]] = Path(dest, hit[1])
            t.extract(m, dest, filter='data')
    return list(found.values())
