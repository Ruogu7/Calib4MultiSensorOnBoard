"""Matplotlib figures for the Word validation report.

Chinese labels are used when a CJK font is installed; otherwise English labels are used
so that missing glyphs never produce unreadable figures.
"""
import logging
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)
CJK_FONTS = ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC',
             'WenQuanYi Micro Hei', 'PingFang SC', 'Heiti SC')
GOOD, BAD, NEUTRAL = '#4e9a52', '#d1495b', '#8c8c8c'


class FigureMaker:
    def __init__(self, folder):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        self.plt = plt
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        names = {f.name for f in font_manager.fontManager.ttflist}
        font = next((n for n in CJK_FONTS if n in names), None)
        self.cjk = font is not None
        self.rc = {'axes.unicode_minus': False, 'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.35,
                   'axes.titlesize': 10, 'legend.fontsize': 8}
        if font:
            self.rc.update({'font.family': 'sans-serif', 'font.sans-serif': [font, 'DejaVu Sans']})
        else:
            LOG.warning('No CJK font found; report figures use English labels')

    def t(self, zh, en):
        return zh if self.cjk else en

    def _save(self, fig, name):
        path = self.folder / name
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        self.plt.close(fig)
        return path

    # ------------------------------------------------------------------ GNSS
    def gnss_residuals(self, gnss, limit_m):
        t = np.asarray(gnss['holdout_time_s'], float)
        r = np.asarray(gnss['residual_m'], float).reshape(-1, 3) * 100.0
        if not len(t):
            return None
        rmse = gnss['position_m']['rmse'] * 100.0
        with self.plt.rc_context(self.rc):
            fig, (a1, a2) = self.plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True,
                                             gridspec_kw=dict(height_ratios=[1.6, 1.0]))
            labels = (self.t('东向 E', 'East'), self.t('北向 N', 'North'), self.t('天向 U', 'Up'))
            for k, (label, color) in enumerate(zip(labels, ('#1f77b4', '#ff7f0e', '#2ca02c'))):
                a1.plot(t, r[:, k], '.-', ms=3, lw=0.8, color=color, label=label)
            a1.axhline(0.0, color='k', lw=0.6)
            a1.set_ylabel(self.t('分量残差 (cm)', 'Component (cm)'))
            a1.legend(ncol=3, loc='upper right')
            norm = np.linalg.norm(r, axis=1)
            a2.plot(t, norm, '.-', color='#444444', ms=3, lw=0.8, label=self.t('三维误差', '3D error'))
            a2.axhline(limit_m * 100.0, color=BAD, ls='--', lw=1.0,
                       label=self.t(f'RMSE 门限 {limit_m * 100:.1f} cm', f'RMSE limit {limit_m * 100:.1f} cm'))
            a2.axhline(rmse, color='#1f77b4', ls=':', lw=1.2,
                       label=self.t(f'实测 RMSE {rmse:.2f} cm', f'RMSE {rmse:.2f} cm'))
            a2.set_xlabel(self.t('IMU 时间 (s)', 'IMU time (s)'))
            a2.set_ylabel(self.t('三维误差 (cm)', '3D error (cm)'))
            a2.legend(ncol=3, loc='upper right')
            return self._save(fig, 'fig_gnss_residuals.png')

    def route(self, trajectory, gnss, lever):
        from ..geometry.bspline import SplineTrajectory
        if trajectory is None:
            return None
        spline = SplineTrajectory(float(trajectory['t0']), float(trajectory['dt']),
                                  trajectory['rotations'], trajectory['positions'])
        times = np.linspace(spline.t0 + 2 * spline.dt, spline.t_end - 2 * spline.dt, 1500)
        path = spline.evaluate(times)['p']
        held_t = np.asarray(gnss['holdout_time_s'], float)
        with self.plt.rc_context(self.rc):
            fig, ax = self.plt.subplots(figsize=(7.2, 4.2))
            ax.plot(path[:, 0], path[:, 1], color='#1f3864', lw=1.4, label=self.t('估计 IMU 轨迹', 'Estimated IMU path'))
            if len(held_t):
                ev = spline.evaluate(held_t)
                antenna = ev['p'] + ev['R'] @ np.asarray(lever, float)
                measured = antenna - np.asarray(gnss['residual_m'], float).reshape(-1, 3)
                error = np.linalg.norm(np.asarray(gnss['residual_m'], float).reshape(-1, 3), axis=1) * 100
                sc = ax.scatter(measured[:, 0], measured[:, 1], c=error, s=14, cmap='viridis', zorder=3,
                                label=self.t('留出 RTK 固定解', 'Held-out RTK fixes'))
                bar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
                bar.set_label(self.t('三维误差 (cm)', '3D error (cm)'))
            ax.plot(path[0, 0], path[0, 1], 'o', color=GOOD, ms=6, label=self.t('起点', 'Start'))
            ax.plot(path[-1, 0], path[-1, 1], 's', color=BAD, ms=6, label=self.t('终点', 'End'))
            ax.set_aspect('equal', adjustable='datalim')
            ax.set_xlabel(self.t('东向 (m)', 'East (m)'))
            ax.set_ylabel(self.t('北向 (m)', 'North (m)'))
            ax.legend(loc='best')
            return self._save(fig, 'fig_route.png')

    # --------------------------------------------------------------- cameras
    def camera_reprojection(self, cameras, limit_px):
        names = [n for n, v in cameras.items() if v.get('rmse') is not None]
        if not names:
            return None
        median = np.array([cameras[n]['median'] for n in names])
        rmse = np.array([cameras[n]['rmse'] for n in names])
        p95 = np.array([cameras[n]['p95'] for n in names])
        x = np.arange(len(names))
        with self.plt.rc_context(self.rc):
            fig, ax = self.plt.subplots(figsize=(7.2, 3.8))
            ax.bar(x - 0.2, median, 0.4, color='#5b8db8', label=self.t('中位数', 'Median'))
            ax.bar(x + 0.2, rmse, 0.4, color=[GOOD if v <= limit_px else BAD for v in rmse],
                   label=self.t('RMSE（判定量）', 'RMSE (judged)'))
            ax.plot(x, p95, 'k_', ms=12, mew=1.5, label='P95')
            ax.axhline(limit_px, color=BAD, ls='--', lw=1.0,
                       label=self.t(f'RMSE 门限 {limit_px:g} px', f'RMSE limit {limit_px:g} px'))
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=35, ha='right')
            ax.set_ylabel(self.t('留出重投影误差 (px)', 'Held-out reprojection (px)'))
            ax.legend(ncol=4, loc='upper left')
            return self._save(fig, 'fig_camera_reprojection.png')

    def camera_pairs(self, pairs, names):
        index = {n: k for k, n in enumerate(names)}
        n = len(names)
        value = np.full((n, n), np.nan)
        for key, item in pairs.items():
            a, b = key.split('__')
            if item.get('status') == 'measured' and a in index and b in index:
                value[index[a], index[b]] = value[index[b], index[a]] = item['median'] * 1000.0
        with self.plt.rc_context(dict(self.rc, **{'axes.grid': False})):
            fig, ax = self.plt.subplots(figsize=(7.0, 5.6))
            ax.imshow(np.zeros((n, n)), cmap='Greys', vmin=0, vmax=8)
            masked = np.ma.masked_invalid(value)
            im = ax.imshow(masked, cmap='YlOrRd', vmin=0, vmax=max(5.0, np.nanmax(value) if np.isfinite(value).any() else 5.0))
            for i in range(n):
                for j in range(n):
                    if i == j:
                        ax.text(j, i, '—', ha='center', va='center', fontsize=7, color='#666666')
                    elif np.isfinite(value[i, j]):
                        ax.text(j, i, f'{value[i, j]:.1f}', ha='center', va='center', fontsize=7)
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(names, rotation=50, ha='right', fontsize=7)
            ax.set_yticklabels(names, fontsize=7)
            bar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
            bar.set_label(self.t('Sampson 代理中位数 (mrad)', 'Median Sampson proxy (mrad)'))
            ax.set_title(self.t('灰色：共视特征不足，未评估', 'Grey: insufficient overlap, not evaluated'))
            return self._save(fig, 'fig_camera_pairs.png')

    # ----------------------------------------------------------------- LiDAR
    def lidar_map(self, lidars, limit_m):
        names = [n for n, v in lidars.items() if v.get('rmse') is not None]
        if not names:
            return None
        get = lambda key: np.array([lidars[n][key] for n in names]) * 100.0
        median, rmse, p95 = get('median'), get('rmse'), get('p95')
        x = np.arange(len(names))
        with self.plt.rc_context(self.rc):
            fig, ax = self.plt.subplots(figsize=(7.2, 3.4))
            ax.bar(x - 0.27, median, 0.27, color='#5b8db8', label=self.t('中位数', 'Median'))
            ax.bar(x, p95, 0.27, color='#a6bddb', label='P95')
            ax.bar(x + 0.27, rmse, 0.27, color=[GOOD if v <= limit_m * 100 else BAD for v in rmse],
                   label=self.t('RMSE（判定量）', 'RMSE (judged)'))
            ax.axhline(limit_m * 100, color=BAD, ls='--', lw=1.0,
                       label=self.t(f'RMSE 门限 {limit_m * 100:.1f} cm', f'RMSE limit {limit_m * 100:.1f} cm'))
            for k, n in enumerate(names):
                ax.text(k, max(rmse[k], p95[k]) + 0.15, f"{100 * lidars[n]['matched_fraction']:.0f}%",
                        ha='center', fontsize=7, color='#444444')
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=20, ha='right')
            ax.set_ylabel(self.t('点到面距离 (cm)', 'Point-plane distance (cm)'))
            ax.set_title(self.t('柱顶数字：留出点的面元匹配比例', 'Numbers: matched fraction'), fontsize=8)
            ax.legend(ncol=4, loc='upper left')
            return self._save(fig, 'fig_lidar_map.png')

    def lidar_pairs(self, pairs, names, limit_m):
        index = {n: k for k, n in enumerate(names)}
        n = len(names)
        value = np.full((n, n), np.nan)
        for key, item in pairs.items():
            a, b = key.split('__')
            if item.get('rmse') is not None and a in index and b in index:
                value[index[a], index[b]] = value[index[b], index[a]] = item['rmse'] * 100.0
        with self.plt.rc_context(dict(self.rc, **{'axes.grid': False})):
            fig, ax = self.plt.subplots(figsize=(6.2, 4.8))
            ax.imshow(np.zeros((n, n)), cmap='Greys', vmin=0, vmax=8)
            top = np.nanmax(value) if np.isfinite(value).any() else limit_m * 200
            im = ax.imshow(np.ma.masked_invalid(value), cmap='RdYlGn_r', vmin=0, vmax=max(top, limit_m * 200))
            for i in range(n):
                for j in range(n):
                    if i == j:
                        text = '—'
                    elif np.isfinite(value[i, j]):
                        text = f'{value[i, j]:.1f}'
                    else:
                        text = self.t('无重叠', 'n/a')
                    ax.text(j, i, text, ha='center', va='center', fontsize=7)
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(names, rotation=35, ha='right', fontsize=8)
            ax.set_yticklabels(names, fontsize=8)
            bar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
            bar.set_label(self.t(f'点面 RMSE (cm)，门限 {limit_m * 100:.1f} cm', f'Point-plane RMSE (cm), limit {limit_m * 100:.1f}'))
            return self._save(fig, 'fig_lidar_pairs.png')

    # ------------------------------------------------------------ residuals
    def residuals(self, groups, rms_flag, fraction_flag):
        names = list(groups)
        if not names:
            return None
        rms = np.array([groups[n]['whitened_rmse'] for n in names])
        frac = np.array([groups[n]['fraction_abs_over_3_29'] for n in names]) * 100
        y = np.arange(len(names))
        with self.plt.rc_context(self.rc):
            fig, (a1, a2) = self.plt.subplots(1, 2, figsize=(7.2, 0.24 * len(names) + 1.4), sharey=True)
            a1.barh(y, rms, color=[BAD if v > rms_flag else '#5b8db8' for v in rms])
            a1.axvline(1.0, color='k', lw=0.8, ls=':', label=self.t('理想值 1', 'Ideal 1'))
            a1.axvline(rms_flag, color=BAD, lw=1.0, ls='--', label=self.t(f'关注线 {rms_flag:g}', f'Flag {rms_flag:g}'))
            a1.set_xlabel(self.t('白化残差 RMS', 'Whitened RMS'))
            a1.legend(loc='lower right')
            a2.barh(y, frac, color=[BAD if v > fraction_flag * 100 else '#5b8db8' for v in frac])
            a2.axvline(0.1, color='k', lw=0.8, ls=':', label=self.t('高斯 0.1%', 'Gaussian 0.1%'))
            a2.axvline(fraction_flag * 100, color=BAD, lw=1.0, ls='--',
                       label=self.t(f'关注线 {fraction_flag * 100:g}%', f'Flag {fraction_flag * 100:g}%'))
            a2.set_xlabel(self.t('|白化残差|>3.29 的比例 (%)', 'Fraction |r|>3.29 (%)'))
            a2.legend(loc='lower right')
            a1.set_yticks(y)
            a1.set_yticklabels(names, fontsize=7.5)
            a1.invert_yaxis()
            return self._save(fig, 'fig_residuals.png')

    # ----------------------------------------------------------------- truth
    def truth(self, truth, limits):
        sensors = {k: v for k, v in truth['sensors'].items() if k != 'gnss'}
        names = list(sensors)
        if not names:
            return None
        gnss = truth['sensors'].get('gnss')
        panels = [
            (self.t('旋转误差 (°)', 'Rotation error (deg)'), [sensors[n]['rotation_error_deg'] for n in names],
             None, limits['rotation_deg']),
            (self.t('平移/杆臂误差 (cm)', 'Translation/lever error (cm)'),
             [100 * sensors[n]['translation_error_m'] for n in names],
             None if gnss is None else 100 * gnss['lever_error_m'], 100 * limits['translation_m']),
            (self.t('|时间偏移误差| (ms)', '|Time error| (ms)'), [abs(sensors[n]['time_error_ms']) for n in names],
             None if gnss is None else abs(gnss['time_error_ms']), limits['time_ms']),
        ]
        labels = names + (['gnss'] if gnss is not None else [])
        with self.plt.rc_context(self.rc):
            fig, axes = self.plt.subplots(3, 1, figsize=(7.2, 7.4), sharex=True)
            for ax, (ylabel, values, gnss_value, limit) in zip(axes, panels):
                values = np.maximum(np.array(values, float), 1e-4)
                x = np.arange(len(names))
                ax.bar(x, values, color=[GOOD if v <= limit else BAD for v in values])
                if gnss_value is not None:
                    lever_limit = 100 * limits['lever_m'] if 'cm' in ylabel else limit
                    ax.bar([len(names)], [max(gnss_value, 1e-4)],
                           color=GOOD if gnss_value <= lever_limit else BAD, hatch='//', edgecolor='white')
                    if 'cm' in ylabel:
                        ax.hlines(lever_limit, len(names) - 0.4, len(names) + 0.4, colors=BAD, linestyles=':')
                ax.axhline(limit, color=BAD, ls='--', lw=1.0,
                           label=self.t(f'示例门限 {limit:g}', f'Limit {limit:g}'))
                ax.set_yscale('log')
                ax.set_ylabel(ylabel)
                ax.legend(loc='upper right')
            axes[-1].set_xticks(np.arange(len(labels)))
            axes[-1].set_xticklabels(labels, rotation=40, ha='right')
            axes[0].set_title(self.t('绿色：满足示例门限；红色：未满足；斜线：GNSS', 'Green: within limit; red: exceeds; hatched: GNSS'),
                              fontsize=8)
            return self._save(fig, 'fig_truth_errors.png')

    # -------------------------------------------------------------- solver
    def solver(self, history, prefit):
        if not history:
            return None
        stages = []
        for item in history:
            if item.get('accepted') and item.get('trial_cost') is not None:
                stages.append((item.get('stage', '?'), item.get('outer', 0), item['trial_cost']))
        with self.plt.rc_context(self.rc):
            columns = 2 if prefit else 1
            fig, axes = self.plt.subplots(1, columns, figsize=(7.2, 3.3),
                                         gridspec_kw=dict(width_ratios=[1, 2.4] if prefit else [1]))
            axes = np.atleast_1d(axes)
            if prefit:
                costs = [h['trial_cost'] for h in prefit if h.get('accepted')]
                axes[0].plot(range(len(costs)), costs, 'o-', ms=3, color='#7f7f7f')
                axes[0].set_title(self.t('GNSS/IMU 运动学预拟合', 'GNSS/IMU prefit'))
                axes[0].set_xlabel(self.t('接受步', 'Accepted step'))
                axes[0].set_ylabel(self.t('鲁棒目标函数', 'Robust objective'))
            ax = axes[-1]
            colors = {}
            palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#8c564b', '#e377c2']
            previous = None
            for k, (stage, outer, cost) in enumerate(stages):
                color = colors.setdefault(stage, palette[len(colors) % len(palette)])
                ax.plot(k, cost, 'o', ms=4, color=color, label=stage if stage not in [s for s, _, _ in stages[:k]] else None)
                if previous is not None and previous != (stage, outer):
                    ax.axvline(k - 0.5, color='#bbbbbb', lw=0.8, ls=':')
                previous = (stage, outer)
            ax.set_xlabel(self.t('接受的 LM 步（虚线：外循环重关联）', 'Accepted LM step (dotted: re-association)'))
            ax.set_ylabel(self.t('鲁棒目标函数', 'Robust objective'))
            ax.legend(loc='upper right', fontsize=7)
            return self._save(fig, 'fig_solver.png')

    def excitation(self, windows, threshold):
        if not windows:
            return None
        start = np.array([w['start_s'] for w in windows])
        values = np.maximum(np.array([w['eigenvalues'] for w in windows]), 1e-12)
        with self.plt.rc_context(self.rc):
            fig, ax = self.plt.subplots(figsize=(7.2, 3.0))
            for k, label in enumerate((r'$\lambda_1$', r'$\lambda_2$', r'$\lambda_3$')):
                ax.semilogy(start, values[:, k], 'o-', ms=3, label=label)
            ax.axhline(threshold, color=BAD, ls='--', lw=1.0,
                       label=self.t(f'最小激励门限 {threshold:g}', f'Excitation limit {threshold:g}'))
            ax.set_xlabel(self.t('窗口起始时间 (s)', 'Window start (s)'))
            ax.set_ylabel(r'$\mathrm{eig}(\mathbf{M}_\omega)\ \mathrm{(rad/s)}^2$')
            ax.legend(ncol=4, loc='lower right')
            return self._save(fig, 'fig_excitation.png')

    def observability(self, eigenvalues):
        if not eigenvalues:
            return None
        values = np.sort(np.maximum(np.asarray(eigenvalues, float), 1e-12))
        with self.plt.rc_context(self.rc):
            fig, ax = self.plt.subplots(figsize=(7.2, 3.0))
            ax.semilogy(np.arange(1, len(values) + 1), values, '.-', ms=3, color='#1f3864')
            ax.axhline(1.0, color=BAD, ls='--', lw=1.0,
                       label=self.t('λ = 1：恰好达到目标精度', 'lambda = 1: target precision'))
            weak = int(np.sum(values < 1.0))
            ax.fill_between(np.arange(1, len(values) + 1), 1e-12, 1.0, color=BAD, alpha=0.06)
            ax.set_ylim(max(values.min() / 3, 1e-6), values.max() * 3)
            ax.set_xlabel(self.t('特征值序号（升序）', 'Eigenvalue index (ascending)'))
            ax.set_ylabel(self.t('尺度化信息特征值 λ', 'Scaled information eigenvalue'))
            ax.set_title(self.t(f'{weak} 个方向 λ < 1（仅数据信息，未计外参先验）',
                                f'{weak} directions with lambda < 1 (data only)'), fontsize=9)
            ax.legend(loc='lower right')
            return self._save(fig, 'fig_observability.png')
