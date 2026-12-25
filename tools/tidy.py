"""Take named videos of our own channel off the public page by making them PRIVATE (never deletes, so it can be undone in YouTube Studio).
Usage: TIDY_IDS="id1,id2" python3 tools/tidy.py        Run from the 'Hide videos' action only."""
import json, os, re, sys, urllib.parse, publish as P
ids = [i for i in re.split(r'[\s,]+', os.environ.get('TIDY_IDS', '')) if i]
if not ids or len(ids) > 40 or any(not re.fullmatch(r'[\w-]{11}', i) for i in ids): sys.exit('Give 1 to 40 video ids.')
auth = P.login(); bad = 0
items = json.load(P.call(P.GAPI + '/youtube/v3/videos?part=status,snippet&id=' + ','.join(ids), headers=auth))['items']
for v in items:
    if v['snippet']['channelId'] != P.YT_CHANNEL: print('not ours, skipped', v['id']); bad += 1; continue
    st = {k: v['status'][k] for k in ('embeddable', 'license', 'publicStatsViewable', 'selfDeclaredMadeForKids', 'containsSyntheticMedia') if k in v['status']}
    try:
        r = json.load(P.call(P.GAPI + '/youtube/v3/videos?part=status', json.dumps({'id': v['id'], 'status': {**st, 'privacyStatus': 'private'}}).encode(), {**auth, 'Content-Type': 'application/json'}, 'PUT'))
        print(r['status']['privacyStatus'], v['id'], v['snippet']['title'])
    except RuntimeError as e:
        print('FAILED', v['id'], str(e)[:300]); bad += 1
        if 'insufficient' in str(e).lower(): break
sys.exit(1 if bad else 0)
