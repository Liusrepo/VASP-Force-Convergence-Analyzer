#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VTST-VASP Force Convergence Analyzer
For VASP compiled with VTST code (considers stress tensor)
Author: Leo; lyx034486@gmail.com
Plot optimized by Claude
"""

import re
import math
import time
from collections import Counter


class VTSTForceAnalyzer:

    def __init__(self, poscar_file="POSCAR", incar_file="INCAR", outcar_file="OUTCAR"):
        self.poscar_file = poscar_file
        self.incar_file = incar_file
        self.outcar_file = outcar_file
        self.atom_data = []
        self.ionic_steps = []
        self.ediffg = 0.05

    def parse_incar(self):
        try:
            with open(self.incar_file, 'r') as f:
                for line in f:
                    if 'EDIFFG' in line and not line.strip().startswith('#'):
                        match = re.search(r'EDIFFG\s*=\s*([+-]?[\d.]+(?:[eEdD][+-]?\d+)?)', line, re.I)
                        if match:
                            val = match.group(1).replace('D', 'E').replace('d', 'E')
                            self.ediffg = abs(float(val))
                            return self.ediffg
        except IOError:
            print(f"Warning: INCAR not found, using default EDIFFG = {self.ediffg} eV/A")
        return self.ediffg

    def parse_poscar(self):
        try:
            with open(self.poscar_file, 'r') as f:
                lines = [ln.rstrip('\n') for ln in f]

            if len(lines) < 8:
                raise ValueError("POSCAR too short")

            elements = lines[5].split()
            try:
                counts = [int(x) for x in lines[6].split()]
            except ValueError:
                elements = ['X']
                counts = [sum(int(x) for x in lines[5].split())]

            if len(elements) != len(counts):
                raise ValueError("Elements and counts mismatch")

            total_atoms = sum(counts)

            selective_idx = -1
            for i, line in enumerate(lines[7:], 7):
                if line.strip().lower().startswith('selective'):
                    selective_idx = i
                    break

            coord_start = 8
            if selective_idx != -1:
                coord_start = selective_idx + 2
            else:
                for i in range(7, min(10, len(lines))):
                    if lines[i].strip().lower().startswith(('d', 'c')):
                        coord_start = i + 1
                        break

            atom_data = []
            atom_idx = 0
            for elem, count in zip(elements, counts):
                for _ in range(count):
                    atom_idx += 1
                    atom_data.append({
                        'index': atom_idx,
                        'element': elem,
                        'movable': True,
                        'constraints': (True, True, True)
                    })

            for i, atom in enumerate(atom_data):
                line_idx = coord_start + i
                if line_idx >= len(lines):
                    break
                line = lines[line_idx].strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) >= 6 and selective_idx != -1:
                    tx = parts[3].upper().startswith('T')
                    ty = parts[4].upper().startswith('T')
                    tz = parts[5].upper().startswith('T')
                    atom['movable'] = tx or ty or tz
                    atom['constraints'] = (tx, ty, tz)

            self.atom_data = atom_data
            return atom_data

        except IOError:
            print("Warning: POSCAR not found")
            return []
        except ValueError as e:
            print(f"Error: {e}")
            return []

    def parse_outcar(self):
        FORCES_RE = re.compile(r'FORCES:\s*max atom,\s*RMS\s+([\d.]+)\s+([\d.]+)')
        FORCE_TOTAL_RE = re.compile(r'FORCE total and by dimension\s+([\d.]+)\s+([\d.]+)')
        STRESS_RE = re.compile(r'Stress total and by dimension\s+([\d.]+)\s+([\d.]+)')
        HEADER_RE = re.compile(r'POSITION\s+TOTAL-FORCE', re.I)
        DASH_RE = re.compile(r'^-+$')

        try:
            ionic_steps = []
            per_atom_forces = []
            in_force_block = False
            skip_dash = False
            pending_step = None

            with open(self.outcar_file, 'r') as f:
                for line in f:
                    line = line.rstrip('\n')

                    if HEADER_RE.search(line):
                        in_force_block = True
                        skip_dash = True
                        per_atom_forces = []
                        continue

                    if in_force_block:
                        if skip_dash:
                            skip_dash = False
                            continue

                        stripped = line.strip()
                        if DASH_RE.match(stripped) or not stripped:
                            in_force_block = False
                            continue

                        parts = stripped.split()
                        if len(parts) >= 6:
                            try:
                                px, py, pz = float(parts[0]), float(parts[1]), float(parts[2])
                                fx, fy, fz = float(parts[3]), float(parts[4]), float(parts[5])
                                mag = math.sqrt(fx*fx + fy*fy + fz*fz)
                                per_atom_forces.append({
                                    'position': (px, py, pz),
                                    'force': (fx, fy, fz),
                                    'magnitude': mag
                                })
                            except ValueError:
                                continue
                        continue

                    m = FORCES_RE.search(line)
                    if m:
                        pending_step = {
                            'max_force': float(m.group(1)),
                            'rms_force': float(m.group(2)),
                            'per_atom_forces': per_atom_forces[:]
                        }
                        continue

                    if pending_step:
                        m = FORCE_TOTAL_RE.search(line)
                        if m:
                            pending_step['force_total'] = float(m.group(1))
                            continue

                        m = STRESS_RE.search(line)
                        if m:
                            pending_step['stress_total'] = float(m.group(1))
                            ionic_steps.append(pending_step)
                            pending_step = None
                            continue

            if pending_step:
                ionic_steps.append(pending_step)

            self.ionic_steps = ionic_steps
            return ionic_steps

        except IOError:
            print("Error: OUTCAR not found")
            return []

    def identify_problematic_atoms(self):
        if not self.ionic_steps or not self.atom_data:
            return []

        final_step = self.ionic_steps[-1]
        per_atom = final_step.get('per_atom_forces', [])
        problematic = []

        for i, atom in enumerate(self.atom_data):
            if i >= len(per_atom):
                break
            if not atom['movable']:
                continue

            force_data = per_atom[i]
            constraints = atom['constraints']
            fx, fy, fz = force_data['force']

            eff_fx = fx if constraints[0] else 0.0
            eff_fy = fy if constraints[1] else 0.0
            eff_fz = fz if constraints[2] else 0.0
            eff_mag = math.sqrt(eff_fx**2 + eff_fy**2 + eff_fz**2)

            if eff_mag > self.ediffg:
                problematic.append({
                    'index': atom['index'],
                    'element': atom['element'],
                    'position': force_data.get('position', (0, 0, 0)),
                    'force_magnitude': eff_mag,
                    'force_vector': (eff_fx, eff_fy, eff_fz),
                    'constraints': constraints
                })

        problematic.sort(key=lambda x: x['force_magnitude'], reverse=True)
        return problematic

    def _get_nice_ticks(self, vmin, vmax):
        """Generate 'nice' tick values for log scale axis.
        
        Professional plotting convention: use 1-2-5 sequence
        (1, 2, 5, 10, 20, 50, 100, ...) or (0.1, 0.2, 0.5, 1, 2, 5, ...)
        """
        # Standard "nice" values per decade
        nice_per_decade = [1.0, 2.0, 5.0]
        
        log_min = math.floor(math.log10(vmin))
        log_max = math.ceil(math.log10(vmax))
        
        ticks = []
        for exp in range(log_min - 1, log_max + 2):
            for mult in nice_per_decade:
                val = mult * (10 ** exp)
                if vmin * 0.95 <= val <= vmax * 1.05:
                    ticks.append(val)
        
        return sorted(set(ticks))

    def plot_convergence(self, width=80, height=20):
        """Generate ASCII scatter plot with professional data visualization.
        
        Design principles:
        1. Y-axis tightly fits DATA range (not arbitrary padding)
        2. Use '*' for universal shell compatibility  
        3. Nice tick values (1-2-5 sequence)
        4. EDIFFG threshold shown only when relevant to data
        5. No distracting grid lines - clean scatter plot
        """
        if not self.ionic_steps:
            print("No data for plotting")
            return

        max_forces = [s['max_force'] for s in self.ionic_steps]
        n = len(max_forces)
        
        # Data statistics
        f_min, f_max = min(max_forces), max(max_forces)
        f_first, f_last = max_forces[0], max_forces[-1]
        
        # === KEY: Y-axis range based on DATA ===
        # Small padding (10%) to avoid points touching axes
        log_data_min = math.log10(f_min)
        log_data_max = math.log10(f_max)
        log_range = log_data_max - log_data_min
        
        # Handle flat data (all similar values)
        if log_range < 0.1:
            log_range = 0.2
            
        padding = log_range * 0.1
        log_min = log_data_min - padding
        log_max = log_data_max + padding
        
        # Include EDIFFG only if it's within 0.5 decades of data range
        log_ediffg = math.log10(self.ediffg)
        ediffg_in_range = (log_min - 0.5) <= log_ediffg <= (log_max + 0.5)
        
        if ediffg_in_range:
            if log_ediffg > log_max:
                log_max = log_ediffg + padding * 0.5
            elif log_ediffg < log_min:
                log_min = log_ediffg - padding * 0.5

        # Canvas setup
        left_margin = 9
        plot_w = width - left_margin - 2
        plot_h = height - 4

        canvas = [[' ' for _ in range(width)] for _ in range(height)]

        # Draw axes
        for y in range(plot_h + 1):
            canvas[y][left_margin] = '|'
        for x in range(left_margin, left_margin + plot_w + 1):
            canvas[plot_h][x] = '-'
        canvas[plot_h][left_margin] = '+'

        def put_text(row, col, s):
            for i, ch in enumerate(s):
                if 0 <= row < len(canvas) and 0 <= col + i < len(canvas[0]):
                    canvas[row][col + i] = ch

        def fmt_force(v):
            """Smart formatting based on magnitude."""
            if v >= 1:
                return f"{v:.1f}"
            elif v >= 0.1:
                return f"{v:.2f}"
            elif v >= 0.01:
                return f"{v:.3f}"
            elif v >= 0.001:
                return f"{v:.4f}"
            else:
                return f"{v:.1e}"

        def map_y(fv):
            """Map force value to canvas row."""
            eps = 1e-15
            log_v = math.log10(max(fv, eps))
            if log_max == log_min:
                t = 0.5
            else:
                t = (log_v - log_min) / (log_max - log_min)
            t = max(0.0, min(1.0, t))
            return int(round((1 - t) * (plot_h - 1)))

        def map_x(i):
            """Map step index to canvas column."""
            if n == 1:
                return left_margin + plot_w // 2
            return left_margin + 1 + int(round(i * (plot_w - 2) / (n - 1)))

        # === Y-axis tick marks (nice values) ===
        nice_ticks = self._get_nice_ticks(10**log_min, 10**log_max)
        
        # Limit to ~5 ticks for readability
        if len(nice_ticks) > 6:
            step = len(nice_ticks) // 5
            nice_ticks = nice_ticks[::step]
        
        for tv in nice_ticks:
            row = map_y(tv)
            if 0 <= row < plot_h:
                label = fmt_force(tv)
                put_text(row, left_margin - len(label) - 1, label)
                canvas[row][left_margin] = '+'

        # === EDIFFG threshold line ===
        if ediffg_in_range:
            y_thr = map_y(self.ediffg)
            if 0 <= y_thr < plot_h:
                # Draw threshold as dashed line
                for x in range(left_margin + 1, left_margin + plot_w + 1):
                    if x % 3 != 0:  # Dashed pattern
                        canvas[y_thr][x] = '-'
                # Label on right
                thr_label = f" EDIFFG={self.ediffg:.2g}"
                put_text(y_thr, left_margin + plot_w + 1, thr_label)

        # === X-axis labels ===
        put_text(plot_h + 1, left_margin, "1")
        if n > 2:
            mid_step = n // 2 + 1
            mid_x = map_x(n // 2)
            put_text(plot_h + 1, mid_x - len(str(mid_step)) // 2, str(mid_step))
        end_label = str(n)
        put_text(plot_h + 1, left_margin + plot_w - len(end_label) + 1, end_label)
        
        # X-axis title
        x_title = "Ionic Step"
        put_text(plot_h + 2, left_margin + (plot_w - len(x_title)) // 2, x_title)

        # === Plot data points with '*' ===
        for i, fv in enumerate(max_forces):
            px, py = map_x(i), map_y(fv)
            if 0 <= py < plot_h and left_margin < px < left_margin + plot_w + 1:
                canvas[py][px] = '*'

        # === Print plot ===
        converged = f_last < self.ediffg
        status_char = "OK" if converged else "!!"
        reduction = (1 - f_last / f_first) * 100 if f_first > 0 else 0
        
        print(f"\nMax Force Convergence [{status_char}] (EDIFFG={self.ediffg:.2g} eV/A)")
        print(f"  Start: {f_first:.4f} -> End: {f_last:.4f} eV/A  ({reduction:+.1f}%)")
        print()
        
        for row in canvas:
            print(''.join(row).rstrip())
        
        # Status summary
        if converged:
            print(f"\n  [CONVERGED] Final force {f_last:.4f} < {self.ediffg:.4f} eV/A")
        else:
            print(f"\n  [NOT CONVERGED] Final force {f_last:.4f} > {self.ediffg:.4f} eV/A")

    def print_report(self):
        print("\n" + "=" * 80)
        print("VTST-VASP Force Convergence Analysis Report")
        print("=" * 80)

        if self.ionic_steps:
            final = self.ionic_steps[-1]
            status = "CONVERGED" if final['max_force'] < self.ediffg else "NOT CONVERGED"
            print(f"\n>>> Status: {status} | Max Force: {final['max_force']:.4f} eV/A | "
                  f"Target: {self.ediffg:.4f} eV/A | Steps: {len(self.ionic_steps)}")

        print("\nConfiguration:")
        print(f"  EDIFFG: {self.ediffg:.4f} eV/A")

        if self.atom_data:
            movable = sum(1 for a in self.atom_data if a['movable'])
            fixed = len(self.atom_data) - movable
            elem_count = Counter(a['element'] for a in self.atom_data)
            print(f"  Total atoms: {len(self.atom_data)}")
            print(f"  Movable atoms: {movable}")
            print(f"  Fixed atoms: {fixed}")
            print(f"  Elements: {dict(elem_count)}")

        if self.ionic_steps:
            nsteps = len(self.ionic_steps)
            print(f"\nOptimization Progress ({nsteps} ionic steps):")
            print("-" * 70)
            print(f"{'Step':>4}  {'Max Force':>12}  {'RMS Force':>12}  {'Stress':>10}  {'Status':<10}")
            print("-" * 70)

            for i, step in enumerate(self.ionic_steps, 1):
                max_f = step['max_force']
                rms_f = step['rms_force']
                stress = step.get('stress_total', 0.0)
                status = "Converged" if max_f < self.ediffg else "Running"
                print(f"{i:4d}  {max_f:12.6f}  {rms_f:12.6f}  {stress:10.4f}  {status:<10}")

            print("-" * 70)

            final = self.ionic_steps[-1]
            if final['max_force'] < self.ediffg:
                print(f"\n  Optimization CONVERGED at step {nsteps}")
                print(f"  Final max force: {final['max_force']:.6f} eV/A (threshold: {self.ediffg:.4f})")
            else:
                print(f"\n  NOT CONVERGED after {nsteps} steps")
                print(f"  Current max force: {final['max_force']:.6f} eV/A (target: < {self.ediffg:.4f})")
                if 'stress_total' in final:
                    print(f"  Current stress: {final['stress_total']:.4f}")

        problematic = self.identify_problematic_atoms()
        if problematic:
            print(f"\nProblematic Atoms (|F| > {self.ediffg:.4f} eV/A):")
            print("-" * 90)
            print(f"{'Rank':>4}  {'Index':>5}  {'Elem':>4}  {'|Force|':>10}  "
                  f"{'X':>8}  {'Y':>8}  {'Z':>8}  {'Fx':>8}  {'Fy':>8}  {'Fz':>8}")
            print("-" * 90)

            for rank, atom in enumerate(problematic[:15], 1):
                px, py, pz = atom['position']
                fx, fy, fz = atom['force_vector']
                print(f"{rank:4d}  {atom['index']:5d}  {atom['element']:>4}  "
                      f"{atom['force_magnitude']:10.4f}  "
                      f"{px:8.3f}  {py:8.3f}  {pz:8.3f}  "
                      f"{fx:8.4f}  {fy:8.4f}  {fz:8.4f}")

            if len(problematic) > 15:
                print(f"... {len(problematic) - 15} more atoms not shown")

            print(f"\nTotal unconverged atoms: {len(problematic)}")

    def run(self):
        print("VTST-VASP Force Convergence Analyzer")
        print("=" * 50)
        start = time.time()

        self.parse_incar()
        self.parse_poscar()
        self.parse_outcar()

        if not self.ionic_steps:
            print("No ionic step data found in OUTCAR")
            return

        self.print_report()
        self.plot_convergence()

        elapsed = time.time() - start
        print(f"\nFinished in {elapsed:.2f}s")


def main():
    analyzer = VTSTForceAnalyzer()
    analyzer.run()


if __name__ == "__main__":
    main()
