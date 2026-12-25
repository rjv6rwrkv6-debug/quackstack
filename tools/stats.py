"""Record public view counts of our own videos in stats.json. Read-only on YouTube."""
import datetime as dt, json, os, pathlib, urllib.parse, urllib.request
ROOT = pathlib.Path(__file__).resolve().parent.parent
def get(url, data=None, h={}):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, data, h), timeout=60))
clean = lambda v: ''.join(c for c in v if c.isascii() and c not in ' \t\r\n"\',')
cred = {k: clean(os.environ.get('YT_' + k.upper(), '')) for k in ('client_id', 'client_secret', 'refresh_token')}
tok = get('https://oauth2.googleapis.com/token', urllib.parse.urlencode({**cred, 'grant_type': 'refresh_token'}).encode())['access_token']
A, H = 'https://www.googleapis.com/youtube/v3/', {'Authorization': 'Bearer ' + tok}
ch = get(A + 'channels?part=statistics,contentDetails&mine=true', h=H)['items'][0]
uploads, ids, page = ch['contentDetails']['relatedPlaylists']['uploads'], [], ''
while len(ids) < 500:
    r = get(A + f'playlistItems?part=contentDetails&maxResults=50&playlistId={uploads}&pageToken={page}', h=H)
    ids += [i['contentDetails']['videoId'] for i in r['items']]; page = r.get('nextPageToken', '')
    if not page: break
names = {(e.get('link') or '').split('v=')[-1].split('/')[-1]: e['name'] for e in json.loads((ROOT / 'posted.json').read_text())}
now, vids = dt.datetime.now(dt.timezone.utc), []
for i in range(0, len(ids), 50):
    for v in get(A + 'videos?part=statistics,snippet,status&id=' + ','.join(ids[i:i + 50]), h=H)['items']:
        if v['status']['privacyStatus'] != 'public': continue      # never publish details of private videos
        s = v['statistics']; age = (now - dt.datetime.fromisoformat(v['snippet']['publishedAt'].replace('Z', '+00:00'))).total_seconds() / 3600
        n = int(s.get('viewCount', 0))
        vids.append({'name': names.get(v['id']), 'id': v['id'], 'title': v['snippet']['title'], 'ageHours': round(age, 1), 'views': n,
                     'viewsPerHour': round(n / max(age, 1), 1), 'likes': int(s.get('likeCount', 0)), 'comments': int(s.get('commentCount', 0))})
p = ROOT / 'stats.json'; old = json.loads(p.read_text()) if p.exists() else {}
c = ch['statistics']; snap = {'at': now.strftime('%Y-%m-%dT%H:%MZ'), 'subscribers': int(c.get('subscriberCount', 0)), 'channelViews': int(c['viewCount'])}
p.write_text(json.dumps({'updated': snap['at'], 'history': (old.get('history', []) + [snap])[-400:], 'videos': sorted(vids, key=lambda x: -x['views'])}, indent=1, ensure_ascii=False) + '\n')
print(snap, len(vids), 'public videos')
