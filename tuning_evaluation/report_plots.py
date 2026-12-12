"""Create lightweight, dependency-free SVG figures for the assignment report."""

import html
import math
from pathlib import Path

BACKGROUND = '#080808'
PANEL = '#181818'
RAISED = '#282828'
BORDER = '#383838'
MUTED = '#ABABAB'
TEXT = '#F5F5F5'
GOLD = '#FFD166'
RED = '#FF626B'
GREEN = '#65FF9B'
BLUE = '#64B5FF'
PURPLE = '#C69BFF'
AGENT_COLORS = {'random': RED, 'simple_centroid': GOLD, 'centroid': GREEN, 'ppo': BLUE}
AGENT_LABELS = {
    'random': 'Random',
    'simple_centroid': 'Simple centroid',
    'centroid': 'Weighted centroid',
    'ppo': 'PPO',
}


def start_svg(title, description, width, height):
    """Return a self-contained SVG canvas with the report theme applied."""
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{html.escape(description)}" '
        f'viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<style>text{font-family:"Source Sans 3","Avenir Next",Arial,sans-serif} '
        '.title{font-size:26px;font-weight:600;fill:#F5F5F5} '
        '.subtitle{font-size:14px;fill:#ABABAB} .label{font-size:14px;fill:#F5F5F5} '
        '.small{font-size:12px;fill:#ABABAB} .axis{stroke:#383838;stroke-width:1} '
        '.grid{stroke:#282828;stroke-width:1} .panel{fill:#181818} '
        '.accent{font-weight:600}</style>',
        f'<title>{html.escape(title)}</title>',
        f'<rect width="{width}" height="{height}" fill="{BACKGROUND}"/>',
    ]


def text(x, y, value, *, size=None, color=TEXT, anchor='start', weight=None, klass=None):
    """Format one escaped SVG text element."""
    attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'text-anchor="{anchor}"', f'fill="{color}"']
    if size:
        attrs.append(f'font-size="{size}px"')
    if weight:
        attrs.append(f'font-weight="{weight}"')
    if klass:
        attrs.append(f'class="{klass}"')
    return f'<text {" ".join(attrs)}>{html.escape(str(value))}</text>'


def rect(x, y, width, height, *, fill=PANEL, stroke=BORDER, radius=14, opacity=1):
    return (
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{radius}" '
        f'fill="{fill}" stroke="{stroke}" opacity="{opacity}"/>'
    )


def line(x1, y1, x2, y2, *, color=BORDER, width=1, dash=None):
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{dash_attr}/>'


def write_svg(path, parts):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text('\n'.join([*parts, '</svg>']) + '\n')
    return destination


def generate_agent_diagram(path):
    """Draw the shared state-to-action pipeline for the four agents."""
    parts = start_svg(
        'Agent and game pipeline',
        'Game state is observed by four alternative agents. Each selects an action for the shared game rules.',
        1160,
        410,
    )
    parts.extend([text(48, 48, 'Agent and game pipeline', size=26, weight=600),
                  text(48, 74, 'All agents receive the same game state and act through the same rules.', klass='subtitle')])
    boxes = [
        (42, 133, 220, 175, BLUE, 'Game observation', ['Player position and lives', 'Alien and laser states', 'Wave and legal actions']),
        (313, 133, 365, 175, GOLD, 'Agent policy', ['Random baseline', 'Simple centroid heuristic', 'Weighted centroid heuristic', 'PPO neural policy']),
        (729, 133, 160, 175, GREEN, 'Action', ['Idle', 'Move west/east', 'Shoot']),
        (940, 133, 180, 175, PURPLE, 'Game logic', ['Standard: professor rules', 'Hard: added progression', 'Collision, score, waves']),
    ]
    for x, y, width, height, color, heading, rows in boxes:
        parts.append(rect(x, y, width, height))
        parts.append(f'<rect x="{x}" y="{y}" width="{width}" height="5" rx="3" fill="{color}"/>')
        parts.append(text(x + 16, y + 32, heading, color=color, size=17, weight=600))
        for index, row in enumerate(rows):
            parts.append(text(x + 16, y + 65 + index * 25, row, size=13, color=TEXT))
    for x1, x2 in ((263, 313), (678, 729), (889, 940)):
        parts.append(line(x1, 220, x2, 220, color=MUTED, width=2))
        parts.append(f'<path d="M {x2-8} 214 L {x2} 220 L {x2-8} 226" fill="none" stroke="{MUTED}" stroke-width="2"/>')
    parts.append(text(48, 355, 'Evaluation uses identical game seeds, starting wave, frame rate and stopping rules for every agent.', klass='small'))
    return write_svg(path, parts)


def _quantile(values, fraction):
    values = sorted(values)
    index = (len(values) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return values[lower]
    return values[lower] * (upper - index) + values[upper] * (index - lower)


def _fmt(value, metric):
    return f'{value:.0f}' if metric in ('score', 'waves_cleared', 'lives_lost') else str(value)


def create_comparison_figure(report, path):
    """Plot individual final-seed results, IQR, median and mean for each agent."""
    width, height = 1320, 960
    parts = start_svg('Final agent comparison', 'Per-seed score, waves and lives lost for all agents and both difficulties.', width, height)
    parts.extend([text(42, 44, 'Final agent comparison', size=26, weight=600),
                  text(42, 69, 'Each dot is one game seed; boxes show the interquartile range and the diamond marks the mean.', klass='subtitle')])
    metrics = [('waves_cleared', 'Waves cleared'), ('score', 'Game score'), ('lives_lost', 'Lives lost')]
    agents = report['metadata']['agents']
    seeds_count = len(report['metadata']['game_seeds'])
    chart_y = [112, 390, 668]
    panel_width, panel_height = 610, 245
    panel_xs = [35, 675]
    for difficulty_index, difficulty in enumerate(report['metadata']['difficulties']):
        parts.append(text(panel_xs[difficulty_index] + 8, 98, difficulty.title() + ' mode', size=17, color=GOLD, weight=600))
    for row_index, (metric, label) in enumerate(metrics):
        for difficulty_index, difficulty in enumerate(report['metadata']['difficulties']):
            left = panel_xs[difficulty_index]
            top = chart_y[row_index]
            parts.append(rect(left, top, panel_width, panel_height, fill=BACKGROUND, stroke=BORDER, radius=10))
            parts.append(text(left + 14, top + 23, label, size=15, color=TEXT, weight=600))
            all_values = [
                game[metric]
                for agent in agents
                for game in report['games'][difficulty][agent]
            ]
            min_value = min(all_values)
            max_value = max(all_values)
            if max_value == min_value:
                min_value -= 1
                max_value += 1
            padding = (max_value - min_value) * 0.1
            low, high = max(0, min_value - padding), max_value + padding
            plot_top, plot_bottom = top + 45, top + panel_height - 49
            def to_y(value):
                return plot_bottom - (value - low) / max(1e-9, high - low) * (plot_bottom - plot_top)
            for tick in range(5):
                value = low + (high - low) * tick / 4
                y = to_y(value)
                parts.append(line(left + 53, y, left + panel_width - 15, y, color=RAISED))
                parts.append(text(left + 45, y + 4, _fmt(value, metric), size=11, color=MUTED, anchor='end'))
            usable_width = panel_width - 100
            for agent_index, agent in enumerate(agents):
                x = left + 92 + usable_width * (agent_index + 0.5) / len(agents)
                values = [game[metric] for game in report['games'][difficulty][agent]]
                q1, median, q3 = (_quantile(values, q) for q in (0.25, 0.5, 0.75))
                low_whisker, high_whisker = min(values), max(values)
                color = AGENT_COLORS[agent]
                parts.append(line(x, to_y(high_whisker), x, to_y(low_whisker), color=color, width=1.5))
                parts.append(line(x - 9, to_y(high_whisker), x + 9, to_y(high_whisker), color=color, width=1.5))
                parts.append(line(x - 9, to_y(low_whisker), x + 9, to_y(low_whisker), color=color, width=1.5))
                box_y = to_y(q3)
                box_height = max(2, to_y(q1) - box_y)
                parts.append(f'<rect x="{x-16:.1f}" y="{box_y:.1f}" width="32" height="{box_height:.1f}" fill="{color}" fill-opacity="0.20" stroke="{color}"/>')
                parts.append(line(x - 16, to_y(median), x + 16, to_y(median), color=color, width=2))
                mean = sum(values) / len(values)
                parts.append(f'<path d="M {x:.1f} {to_y(mean)-5:.1f} l 5 5 l -5 5 l -5 -5 z" fill="{TEXT}" stroke="{BACKGROUND}"/>')
                for point_index, value in enumerate(values):
                    jitter = math.sin((point_index + 1) * 91.7 + agent_index * 11) * 18
                    parts.append(f'<circle cx="{x+jitter:.1f}" cy="{to_y(value):.1f}" r="2.4" fill="{color}" fill-opacity="0.32"/>')
                parts.append(text(x, top + panel_height - 18, AGENT_LABELS[agent], size=11, color=color, anchor='middle'))
            parts.append(text(left + 12, top + panel_height - 17, f'n={seeds_count}', size=11, color=MUTED))
    return write_svg(path, parts)


def create_outcome_figure(report, path):
    """Show how many runs were defeated, capped, or stopped at the tick limit."""
    width, height = 1120, 500
    parts = start_svg('Run endings by agent', 'Stacked run counts by outcome for all agents in standard and hard modes.', width, height)
    parts.extend([text(42, 44, 'Run endings by agent', size=26, weight=600),
                  text(42, 70, 'A cap hit is reported separately from a defeat or tick-limit stop.', klass='subtitle')])
    endings = [('game_over', 'Defeat', RED), ('wave_cap', 'Wave cap', GREEN), ('step_limit', 'Tick limit', GOLD)]
    for mode_index, difficulty in enumerate(report['metadata']['difficulties']):
        panel_x = 42 + mode_index * 535
        parts.append(text(panel_x, 112, difficulty.title() + ' mode', size=17, color=BLUE, weight=600))
        bar_x, bar_width = panel_x + 120, 330
        row_y = 150
        seeds_count = max(1, len(report['metadata']['game_seeds']))
        for agent_index, agent in enumerate(report['metadata']['agents']):
            y = row_y + agent_index * 70
            counts = report['summaries'][difficulty][agent]
            values = [counts['game_over'], counts['capped'], counts['step_limit']]
            parts.append(text(panel_x, y + 21, AGENT_LABELS[agent], size=13, color=AGENT_COLORS[agent]))
            offset = 0
            for (ending, _, color), count in zip(endings, values):
                segment_width = bar_width * count / seeds_count
                if segment_width:
                    parts.append(f'<rect x="{bar_x+offset:.1f}" y="{y}" width="{segment_width:.1f}" height="30" fill="{color}" rx="4"/>')
                offset += segment_width
            parts.append(text(bar_x + bar_width + 12, y + 20, f'{values[0]} / {values[1]} / {values[2]}', size=12, color=TEXT))
        parts.append(text(bar_x, 444, 'Counts shown at right: defeat / cap / tick limit', size=12, color=MUTED))
    legend_y = 480
    for index, (_, label, color) in enumerate(endings):
        x = 340 + index * 160
        parts.append(f'<rect x="{x}" y="{legend_y-13}" width="12" height="12" rx="3" fill="{color}"/>')
        parts.append(text(x + 20, legend_y - 2, label, size=12, color=TEXT))
    return write_svg(path, parts)


def create_behavior_figure(report, path):
    """Plot ship, alien-centroid and diver positions from one saved game trace."""
    trace_data = report.get('behavior_trace', {}).get('standard_weighted_centroid', {})
    trace = trace_data.get('games', [])
    seed = trace_data.get('seed', 'unknown')
    width, height = 1120, 560
    parts = start_svg('Weighted-centroid game behaviour', 'Ship position, weighted and unweighted alien centroids, and diver locations during one seeded game.', width, height)
    parts.extend([text(42, 44, 'Game behaviour: weighted centroid agent', size=26, weight=600),
                  text(42, 70, f'Standard mode · first 1,800 simulation ticks · final seed {seed}', klass='subtitle')])
    if not trace:
        parts.append(text(60, 150, 'No behaviour trace was saved in the evaluation results.', color=RED))
        return write_svg(path, parts)

    left, right, top, bottom = 90, 1060, 120, 445
    parts.append(line(left, top, left, bottom, color=MUTED))
    parts.append(line(left, bottom, right, bottom, color=MUTED))
    max_tick = max(row['tick'] for row in trace)
    for x_value in range(11):
        y = bottom - x_value / 10 * (bottom - top)
        parts.append(line(left, y, right, y, color=RAISED))
        parts.append(text(left - 12, y + 4, x_value, size=11, color=MUTED, anchor='end'))
    for fraction in (0, 0.25, 0.5, 0.75, 1):
        x = left + fraction * (right - left)
        parts.append(line(x, top, x, bottom, color=RAISED))
        parts.append(text(x, bottom + 22, round(max_tick * fraction), size=11, color=MUTED, anchor='middle'))

    def coords(key):
        return [
            (left + row['tick'] / max_tick * (right - left), bottom - row[key] / 10 * (bottom - top))
            for row in trace if row.get(key) is not None
        ]

    def path_for(points, color, width=2):
        if not points:
            return
        data = ' '.join(f'{"M" if index == 0 else "L"} {x:.1f} {y:.1f}' for index, (x, y) in enumerate(points))
        parts.append(f'<path d="{data}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"/>')

    path_for(coords('player_x'), GOLD, 2.4)
    path_for(coords('weighted_centroid_x'), GREEN, 2)
    path_for(coords('mean_alien_x'), BLUE, 1.6)
    for x, y in coords('diver_x')[::5]:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{RED}" fill-opacity="0.7"/>')
    legend = [('Ship', GOLD, False), ('Weighted target', GREEN, False), ('Unweighted mean', BLUE, False), ('Diver x positions', RED, True)]
    for index, (label, color, dotted) in enumerate(legend):
        x = 170 + index * 220
        parts.append(line(x, 500, x + 30, 500, color=color, width=2, dash='3 4' if dotted else None))
        parts.append(text(x + 40, 505, label, size=13, color=TEXT))
    parts.append(text(42, 545, 'The agent holds during attacks and tracks the weighted target between attacks; this trace illustrates behaviour, not performance.', size=12, color=MUTED))
    parts.append(f'<text x="25" y="{(top + bottom) / 2:.1f}" transform="rotate(-90 25 {(top + bottom) / 2:.1f})" text-anchor="middle" font-size="12px" fill="{MUTED}">Horizontal position (cells)</text>')
    parts.append(text((left + right) / 2, 468, 'Simulation tick', size=12, color=MUTED, anchor='middle'))
    parts.append(text(26, (top + bottom) / 2, 'Horizontal position (cells)', size=12, color=MUTED))
    parts.append(text((left + right) / 2, 468, 'Simulation tick', size=12, color=MUTED, anchor='middle'))
    return write_svg(path, parts)


def _selected_candidate(mode):
    chosen = mode['selected_configuration']
    for candidate in mode['candidates']:
        if candidate['configuration'] == chosen:
            return candidate
    raise ValueError(f'Could not locate selected PPO candidate: {chosen}')


def create_learning_curve_figure(report, path):
    """Plot evaluation waves versus PPO training decisions for the selected settings."""
    width, height = 1100, 550
    parts = start_svg('PPO training learning curve', 'Mean waves cleared at periodic policy checkpoints for both game difficulties.', width, height)
    parts.extend(
        [
            text(42, 44, 'PPO learning curve', size=26, weight=600),
            text(
                42,
                70,
                'Five fixed development seeds per checkpoint; band shows variation across three training seeds. Each curve game stops at 50 waves or 200,000 ticks.',
                klass='subtitle',
            ),
        ]
    )
    for mode_index, difficulty in enumerate(report['metadata']['difficulties']):
        left, right = 90 + mode_index * 520, 565 + mode_index * 520
        top, bottom = 125, 432
        candidate = _selected_candidate(report['modes'][difficulty])
        curve_runs = []
        for run in candidate['training_runs']:
            points = run['training'].get('learning_curve', [])
            curve_runs.append({point['decisions']: sum(game['waves_cleared'] for game in point['games']) / len(point['games']) for point in points})
        steps = sorted(set.intersection(*(set(run) for run in curve_runs))) if curve_runs else []
        maximum_y = 50
        parts.extend([text((left + right) / 2, 106, difficulty.title() + ' mode', size=17, color=BLUE, anchor='middle', weight=600),
                      line(left, top, left, bottom, color=MUTED), line(left, bottom, right, bottom, color=MUTED)])
        parts.append(f'<text x="{left - 56}" y="{(top + bottom) / 2:.1f}" transform="rotate(-90 {left - 56} {(top + bottom) / 2:.1f})" text-anchor="middle" font-size="12px" fill="{MUTED}">Mean waves cleared (max 50)</text>')
        for value in (0, 10, 20, 30, 40, 50):
            y = bottom - value / maximum_y * (bottom - top)
            parts.extend([line(left, y, right, y, color=RAISED), text(left - 10, y + 4, value, size=11, color=MUTED, anchor='end')])
        for fraction in (0, 0.25, 0.5, 0.75, 1):
            x = left + fraction * (right - left)
            parts.extend([line(x, top, x, bottom, color=RAISED), text(x, bottom + 20, f'{fraction:.0%}', size=11, color=MUTED, anchor='middle')])
        if not steps:
            parts.append(text(left + 30, 250, 'Learning-curve data is missing.', size=13, color=RED))
            continue
        mean_points = []
        lower_points = []
        upper_points = []
        max_steps = max(steps)
        for step in steps:
            values = [run[step] for run in curve_runs]
            mean = sum(values) / len(values)
            deviation = (sum((value - mean) ** 2 for value in values) / max(1, len(values) - 1)) ** 0.5
            x = left + step / max_steps * (right - left)
            to_y = lambda value: bottom - max(0, min(maximum_y, value)) / maximum_y * (bottom - top)
            mean_points.append((x, to_y(mean)))
            lower_points.append((x, to_y(mean - deviation)))
            upper_points.append((x, to_y(mean + deviation)))
        area = ' '.join(f'{x:.1f},{y:.1f}' for x, y in upper_points + list(reversed(lower_points)))
        parts.append(f'<polygon points="{area}" fill="{GREEN}" fill-opacity="0.15"/>')
        path_d = ' '.join(f'{"M" if index == 0 else "L"} {x:.1f} {y:.1f}' for index, (x, y) in enumerate(mean_points))
        parts.append(f'<path d="{path_d}" fill="none" stroke="{GREEN}" stroke-width="3" stroke-linejoin="round"/>')
        for x, y in mean_points:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{GREEN}"/>')
        parts.append(text((left + right) / 2, 490, 'Training decisions (fraction of 500,000 budget)', size=12, color=MUTED, anchor='middle'))
    return write_svg(path, parts)


def create_final_figures(report, directory):
    """Write all figures needed for the final report."""
    directory = Path(directory)
    create_comparison_figure(report, directory / 'final-comparison.svg')
    create_outcome_figure(report, directory / 'outcome-diagnostics.svg')
    create_behavior_figure(report, directory / 'game-behaviour.svg')
    generate_agent_diagram(directory / 'agent-pipeline.svg')


def create_ppo_learning_curve(report, path):
    """Write the learning-curve figure produced by the all-in-one PPO tuner."""
    return create_learning_curve_figure(report, path)
