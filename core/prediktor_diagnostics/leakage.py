"""Temporal information-leakage check of a schema 2.0 project document.

Rule: a value used to explain a change that starts in year Y must have been
observable at or before Y. Static layers are assumed constant; when the user
declares when they became available (available_year) and that is later than
the first calibration origin, the layer is flagged. Nothing is modified; the
findings are reported with a severity so a user or the GUI can decide.
"""

SEVERITY = ('error', 'warning', 'info')


def _f(sev, code, subject, message, **extra):
    assert sev in SEVERITY  # nosec
    return {'severity': sev, 'code': code, 'subject': subject, 'message': message, **extra}


def temporal_leakage(project):
    """project: dict of a schema 2.0 project. Returns a list of findings."""
    if project.get('schema_version') != '2.0':
        return [_f('info', 'NOT_V2', 'project', 'Only schema 2.0 projects are checked.')]
    hist = sorted(project['historical_lulc'], key=lambda r: r['year'])
    years = [r['year'] for r in hist]
    origins = years[:-1]
    first_origin, last_year = years[0], years[-1]
    out = []
    for r in hist:
        av = r.get('available_year')
        if av is not None and av > r['year']:
            out.append(_f('info', 'LULC_PUBLISHED_LATER', f"LULC {r['year']}",
                          f"Map of {r['year']} was available only in {av}; a retrospective test with it is not strictly prospective.",
                          year=r['year'], available_year=av))
    for p in project.get('predictors', []):
        pid = p['id']
        if p['temporal'] == 'static':
            av = p.get('available_year')
            if av is None:
                out.append(_f('info', 'STATIC_AVAILABILITY_UNKNOWN', pid,
                              'Static predictor without available_year; assumed valid for all calibration origins.'))
            elif av > first_origin:
                late = [y for y in origins if y < av]
                out.append(_f('warning', 'STATIC_AFTER_ORIGIN', pid,
                              f'Static predictor available in {av}, after calibration origins {late}; may carry later information (e.g. present-day roads).',
                              available_year=av, affected_origins=late))
            continue
        obs = {o['year']: o for o in p.get('observations', [])}
        links = {l['lulc_year']: l['observation_year'] for l in p.get('historical_links', [])}
        for y, oy in sorted(links.items()):
            if oy not in obs:
                out.append(_f('error', 'LINK_WITHOUT_OBSERVATION', pid, f'Link {y}->{oy} refers to a missing observation.', lulc_year=y, observation_year=oy))
                continue
            if oy > y:
                out.append(_f('error', 'FUTURE_OBSERVATION', pid,
                              f'LULC {y} is linked to an observation of {oy}; information from after the origin.', lulc_year=y, observation_year=oy))
            oav = obs[oy].get('available_year')
            if oav is not None and oav > y:
                out.append(_f('warning', 'OBSERVATION_PUBLISHED_LATER', pid,
                              f'Observation {oy} used for origin {y} was available only in {oav}.', lulc_year=y, observation_year=oy, available_year=oav))
            if oy < y and y - oy > 10:
                out.append(_f('info', 'STALE_OBSERVATION', pid, f'Origin {y} uses an observation {y - oy} years older.', lulc_year=y, observation_year=oy))
        missing = [y for y in origins if y not in links]
        if missing:
            out.append(_f('warning', 'ORIGIN_WITHOUT_LINK', pid, f'No explicit observation link for origins {missing}.', origins=missing))
        targets = set(project.get('prediction', {}).get('target_years', []))
        proj = {f['target_year']: f for f in p.get('future_projections', [])}
        for t in sorted(targets - set(proj)):
            out.append(_f('warning', 'TARGET_WITHOUT_PROJECTION', pid, f'No future value for target year {t}.', target_year=t))
        for t, f in sorted(proj.items()):
            if t <= last_year:
                out.append(_f('warning', 'PROJECTION_NOT_FUTURE', pid, f'Projection target {t} is not after the last map {last_year}.', target_year=t))
            if f['available_year'] > last_year:
                out.append(_f('info', 'SCENARIO_INPUT', pid,
                              f'Projection for {t} was produced in {f["available_year"]}; results are conditional on this external scenario.',
                              target_year=t, available_year=f['available_year']))
    return out


def summarize(findings):
    return {s: sum(1 for f in findings if f['severity'] == s) for s in SEVERITY}
