# Times builds of solve.vx with and without cubes.
#
#   python3 time_runs.py <out.csv> <rounds> <limit_s> <file list> <input folder> <name=spec>...
#
# A spec is <dir>, to run <dir>/solve with no cubes, or <dir>:<depth>:<tasks>, to run it with
# VX_SAT_CUBES=<depth> and VX_SAT_TASKS=<tasks>. Each line of the file list starts with a path
# under the input folder. Each round and file takes the programs in another order. Before each run,
# the script waits until the CPU is at least 90% idle over one second (macOS `top`).
import csv, os, re, subprocess, sys, time

out, rounds, limit, listing, folder = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5]
progs = []
for a in sys.argv[6:]:
    name, spec = a.split('=', 1)
    progs.append((name, spec.split(':')))
files = [l.split()[0] for l in open(listing) if l.strip()]


def idle():
    t = subprocess.run(['top', '-l', '2', '-n', '0', '-s', '1'], capture_output=True, text=True).stdout
    m = re.findall(r'CPU usage: [\d.]+% user, [\d.]+% sys, ([\d.]+)% idle', t)
    return float(m[-1]) if m else 0.0


with open(out, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['round', 'idle', 'load', 'file', 'program', 'answer', 'wall_s', 'line'])
    for r in range(rounds):
        for i, path in enumerate(files):
            k = (i + r) % len(progs)
            for name, parts in progs[k:] + progs[:k]:
                while True:
                    x = idle()
                    if x >= 90.0:
                        break
                    time.sleep(10)
                env = dict(os.environ, VX_SAT_CNF=os.path.join(folder, path))
                if len(parts) > 1:
                    env['VX_SAT_CUBES'] = parts[1]
                    env['VX_SAT_TASKS'] = parts[2]
                start = time.time()
                try:
                    p = subprocess.run([os.path.join(parts[0], 'solve')], env=env, capture_output=True,
                                       text=True, timeout=limit)
                    wall = time.time() - start
                    line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else 'exit=%d' % p.returncode
                    m = re.search(r'answer=(\w+)', line)
                    answer = m.group(1) if m else 'error'
                    if 'model=wrong' in line:
                        answer = 'wrong'
                except subprocess.TimeoutExpired:
                    wall = time.time() - start
                    answer, line = 'timeout', 'answer=timeout'
                w.writerow([r, x, os.getloadavg()[0], os.path.basename(path)[:8], name, answer, '%.3f' % wall, line])
                f.flush()
