"""Publish the next video in queue/ to the QuackStack YouTube channel directly (YT_* secrets) or, without them, through Buffer.
At most one per run. posted.json is the record that prevents double posting."""
import base64, datetime as dt, json, os, pathlib, sys, time, urllib.error, urllib.parse, urllib.request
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

YT = {k: os.environ.get('YT_' + k.upper(), '').strip() for k in ('client_id', 'client_secret', 'refresh_token')}
RAW = dict(YT)
YT = {k: ''.join(c for c in v if c.isascii() and c not in ' \t\r\n"\',') for k, v in YT.items()}   # tidy up a phone copy-paste
YT_CHANNEL = 'UCecSV0fgKgInuKwxYVqkFlw'
GAPI = os.environ.get('GOOGLE_API', 'https://www.googleapis.com')
GTOKEN = os.environ.get('GOOGLE_TOKEN', 'https://oauth2.googleapis.com/token')

def call(url, data=None, headers=None, method=None, timeout=90):
    try:
        return urllib.request.urlopen(urllib.request.Request(url, data, {**UA, **(headers or {})}, method=method), timeout=timeout)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'YouTube HTTP {e.code}: {e.read().decode()[:600]}')

def login():
    tok = json.load(call(GTOKEN, urllib.parse.urlencode({**YT, 'grant_type': 'refresh_token'}).encode()))['access_token']
    auth = {'Authorization': 'Bearer ' + tok}
    mine = [c['id'] for c in json.load(call(GAPI + '/youtube/v3/channels?part=id&mine=true', headers=auth)).get('items', [])]
    if mine != [YT_CHANNEL]:
        sys.exit(f'The Google login is for channel {mine}, not QuackStack. Nothing was uploaded.')
    return auth

def youtube(log, d, m):
    auth = login()
    data = (d / 'video.mp4').read_bytes()
    body = {'snippet': {'title': m['title'], 'description': m['description'], 'categoryId': m.get('categoryId', '24'), 'defaultLanguage': 'en'},
            'status': {'privacyStatus': 'public', 'selfDeclaredMadeForKids': False}}
    loc = call(GAPI + '/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status', json.dumps(body).encode(),
        {**auth, 'Content-Type': 'application/json; charset=UTF-8', 'X-Upload-Content-Type': 'video/mp4', 'X-Upload-Content-Length': str(len(data))}).headers['Location']
    e = {'name': d.name, 'title': m['title'], 'via': 'youtube', 'status': 'uploading'}
    log.append(e); save(log)               # an upload cut off here stops the queue instead of reposting
    try:
        v = json.load(call(loc, data, {**auth, 'Content-Type': 'video/mp4'}, 'PUT', 900))
    except Exception as x:
        e.update(status='error', error=str(x)[:400]); save(log); sys.exit(f'Upload failed: {x}')
    e.update(status='sent', link='https://www.youtube.com/watch?v=' + v['id'], privacy=v['status']['privacyStatus'],
             sentAt=dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')); save(log)
    print('Uploaded', e['link'], e['privacy'])
    if e['privacy'] != 'public': sys.exit('YouTube did not make the video public.')

def main():
    direct = all(YT.values())
    if '--check' in sys.argv:              # sign-in test only
        print('Set:', {k: bool(v) for k, v in YT.items()})
        t = YT['refresh_token']                # shape only, never the value
        kind = 'refresh token' if t.startswith('1//') else 'ACCESS TOKEN' if t.startswith('ya29') else 'AUTH CODE' if t.startswith(('4/', '4%2F')) else 'CLIENT SECRET' if t.startswith('GOCSPX') else 'unknown'
        print('Token looks like:', kind, '| length', len(t), '| characters tidied away', len(RAW['refresh_token']) - len(t))
        login(); print('OK: signed in to QuackStack. Nothing uploaded.'); return
    if not KEY and not direct:
        print('No upload key is set yet: nothing to do.'); return
    log = json.loads(LOG.read_text())
    if log and log[-1]['status'] not in ('sent', 'error') and log[-1].get('postId'):
        refresh(log[-1]); save(log)
    if log and log[-1]['status'] != 'sent':
        sys.exit(f"Stopped: the last post is '{log[-1]['status']}' ({log[-1].get('error')}). Check the channel before posting more.")
    done = {e['name'] for e in log}
    todo = [d for d in sorted((ROOT / 'queue').iterdir()) if (d / 'video.mp4').exists() and d.name not in done]
    def ready(d):                          # optional hold: "notBefore" in meta.json, UTC
        t = json.loads((d / 'meta.json').read_text()).get('notBefore')
        return not t or dt.datetime.fromisoformat(t.replace('Z', '+00:00')) <= dt.datetime.now(dt.timezone.utc)
    todo = [d for d in todo if ready(d)]
    if not todo:
        print('Queue is empty: nothing to post.'); return
    d = todo[0]; m = json.loads((d / 'meta.json').read_text())
    assert 0 < len(m['title']) <= 100, 'title must be 1-100 characters'
    if direct:
        return youtube(log, d, m)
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
