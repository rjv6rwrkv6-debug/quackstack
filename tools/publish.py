"""Publish the next video in queue/ to the QuackStack YouTube channel through Buffer.
At most one per run. posted.json is the record that prevents double posting."""
import base64, datetime as dt, json, os, pathlib, sys, time, urllib.error, urllib.request
ROOT = pathlib.Path(os.environ.get('QS_ROOT', pathlib.Path(__file__).resolve().parent.parent))
API = os.environ.get('BUFFER_API', 'https://api.buffer.com')
UP = os.environ.get('BUFFER_UPLOADS', 'https://uploads.buffer.com/uploads')
KEY = os.environ.get('BUFFER_API_KEY', '').strip()
CHANNEL = 'quackstack'
WAIT = int(os.environ.get('QS_WAIT', '20'))
LOG = ROOT / 'posted.json'
UA = {'User-Agent': 'quackstack-publisher/1.0'}

def gql(q, v=None):
    r = urllib.request.Request(API, json.dumps({'query': q, 'variables': v or {}}).encode(),
        {'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json', **UA})
    try:
        d = json.load(urllib.request.urlopen(r, timeout=90))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'Buffer HTTP {e.code}: {e.read().decode()[:500]}')
    if d.get('errors'):
        raise RuntimeError('Buffer: ' + '; '.join(e.get('message', '?') for e in d['errors']))
    return d['data']

def find_channel():
    seen = []
    for o in gql('{account{organizations{id}}}')['account']['organizations']:
        for c in gql('query($i:ChannelsInput!){channels(input:$i){id name service}}', {'i': {'organizationId': o['id']}})['channels']:
            seen.append(f"{c['service']}:{c['name']}")
            if c['service'].lower() == 'youtube' and c['name'].replace(' ', '').lower() == CHANNEL:
                return o['id'], c['id']
    sys.exit(f'QuackStack YouTube channel is not connected in Buffer. Found: {seen}')

def upload(f, org):
    b = lambda s: base64.b64encode(s.encode()).decode()
    data = f.read_bytes()
    r = urllib.request.Request(UP, data, {'Authorization': f'Bearer {KEY}', 'Tus-Resumable': '1.0.0',
        'Content-Type': 'application/offset+octet-stream', 'Upload-Length': str(len(data)),
        'Upload-Metadata': f"filename {b(f.name)},organizationId {b(org)}", **UA}, method='POST')
    return json.load(urllib.request.urlopen(r, timeout=300))['id']

def status(pid):
    for err in (' error{message}', ''):
        try:
            return gql('query($i:PostInput!){post(input:$i){status externalLink sentAt%s}}' % err, {'i': {'id': pid}})['post']
        except RuntimeError as e:
            last = e
    raise last

def save(log):
    LOG.write_text(json.dumps(log, indent=2, ensure_ascii=False) + '\n')

def refresh(e):
    p = status(e['postId'])
    e.update(status=p['status'], link=p.get('externalLink'), sentAt=p.get('sentAt'))
    if p.get('error'):
        e['error'] = p['error'].get('message')

def main():
    if not KEY:
        print('BUFFER_API_KEY is not set yet: nothing to do.'); return
    log = json.loads(LOG.read_text())
    if log and log[-1]['status'] not in ('sent', 'error'):
        refresh(log[-1]); save(log)
    if log and log[-1]['status'] != 'sent':
        sys.exit(f"Stopped: the last post is '{log[-1]['status']}' ({log[-1].get('error')}). Check Buffer before posting more.")
    done = {e['name'] for e in log}
    todo = [d for d in sorted((ROOT / 'queue').iterdir()) if (d / 'video.mp4').exists() and d.name not in done]
    if not todo:
        print('Queue is empty: nothing to post.'); return
    d = todo[0]; m = json.loads((d / 'meta.json').read_text())
    assert 0 < len(m['title']) <= 100, 'title must be 1-100 characters'
    org, ch = find_channel()
    due = dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=3)
    if log and log[-1].get('sentAt'):      # Buffer Free: one Short per rolling 24 h
        due = max(due, dt.datetime.fromisoformat(log[-1]['sentAt'].replace('Z', '+00:00')) + dt.timedelta(hours=24, minutes=2))
    if due > dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=3):
        print(f'Too soon after the last post (next slot {due:%F %H:%M} UTC).'); return
    try:
        asset = {'id': upload(d / 'video.mp4', org)}
    except Exception as e:
        print('Direct upload failed, using the public link:', e)
        asset = {'url': f"https://raw.githubusercontent.com/{os.environ['GITHUB_REPOSITORY']}/{os.environ['GITHUB_SHA']}/queue/{d.name}/video.mp4"}
    r = gql('mutation($i:CreatePostInput!){createPost(input:$i){__typename ... on PostActionSuccess{post{id}} ... on MutationError{message}}}',
        {'i': {'channelId': ch, 'text': m['description'], 'schedulingType': 'automatic', 'mode': 'customScheduled',
               'dueAt': due.strftime('%Y-%m-%dT%H:%M:%S.000Z'), 'assets': [{'video': asset}],
               'metadata': {'youtube': {'title': m['title'], 'categoryId': m.get('categoryId', '24'), 'privacy': 'public', 'madeForKids': False}}}})['createPost']
    if 'post' not in r:
        sys.exit(f"Buffer refused the post: {r['__typename']}: {r.get('message')}")
    e = {'name': d.name, 'title': m['title'], 'postId': r['post']['id'], 'dueAt': due.isoformat(), 'status': 'scheduled'}
    log.append(e); save(log)               # recorded before waiting, so a crash can never repost
    print('Scheduled', d.name, 'for', e['dueAt'])
    for _ in range(WAIT):
        if dt.datetime.now(dt.timezone.utc) > due + dt.timedelta(minutes=WAIT): break
        time.sleep(float(os.environ.get('QS_SLEEP', '30')))
        try: refresh(e); save(log)
        except Exception as x: print('status check:', x); continue
        if e['status'] in ('sent', 'error'): break
    print('Status:', e['status'], e.get('link') or e.get('error') or '')
    if e['status'] == 'error': sys.exit(1)

main()
