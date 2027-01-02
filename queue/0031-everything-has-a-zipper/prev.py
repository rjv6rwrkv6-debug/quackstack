"""python3 prev.py: every frame at 540x960. python3 prev.py DIR: final size. Two halves at once."""
import subprocess,sys,tempfile;D=sys.argv[1] if len(sys.argv)>1 else tempfile.gettempdir();m='seg' if len(sys.argv)>1 else 'prev';p=[subprocess.Popen([sys.executable,'anim.py',m,str(a),str(b),f'{D}/s{i}.mp4']) for i,(a,b) in enumerate(((0,225),(225,450)))];print([q.wait() for q in p])
