"""仅在本机网页和 PyTorch 使用不同 Python 时，通过标准输入输出调用同一套 B 接口。"""
import os,sys,subprocess,threading,json,base64,io,atexit
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
_lock=threading.Lock()
_worker=None

def _call(op,*args):
    global _worker
    with _lock:
        if _worker is None or _worker.poll() is not None:
            exe=Path(os.environ['BLOODCELL_ENGINE']).resolve()
            env=dict(os.environ, PYTHONUTF8='1', PYTHONNOUSERSITE='1')
            env.pop('PYTHONPATH',None)
            env.pop('PYTHONHOME',None)
            if os.name=='nt':
                env['PATH']=os.pathsep.join([str(exe.parent),str(exe.parent/'Library/bin'),str(exe.parent/'Scripts'),env['PATH']])
            _worker=subprocess.Popen([str(exe),'-u',str(Path(__file__).resolve())],cwd=ROOT,
                env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf-8')
        _worker.stdin.write(json.dumps([op,args])+'\n')
        _worker.stdin.flush()
        line=_worker.stdout.readline()
        if not line:raise RuntimeError('模型进程退出，请查看启动窗口的报错。')
        res=json.loads(line)
        if 'error' in res:raise ValueError(res['error'])
        return res['value']

def start(config):return _call('start',config)
def send(run_id,action):return _call('send',run_id,action)
def status(run_id):return _call('status',run_id)
def list_runs():return _call('list_runs')
def predict_one(image,checkpoint_path):
    buf=io.BytesIO()
    image.save(buf,format='PNG')
    return _call('predict',base64.b64encode(buf.getvalue()).decode(),str(checkpoint_path))

@atexit.register
def _close():
    if _worker is not None and _worker.poll() is None:
        _worker.stdin.close()
        try:_worker.wait(timeout=3)
        except subprocess.TimeoutExpired: _worker.terminate()

if __name__=='__main__':
    sys.path.insert(0,str(ROOT))
    import control,predict
    from PIL import Image
    def infer(encoded,path):
        target=Path(path).resolve()
        if target.name!='best.pt' or not target.is_relative_to((ROOT/'runs').resolve()):
            raise ValueError('请使用本项目 runs 下的 best.pt')
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as im:
            return predict.predict_one(im.convert('RGB'),target)
    handlers=dict(start=control.start,send=control.send,status=control.status,list_runs=control.list_runs,predict=infer)
    for line in sys.stdin:
        try:
            op,args=json.loads(line)
            reply={'value':handlers[op](*args)}
        except Exception as e: reply={'error':str(e)}
        print(json.dumps(reply),flush=True)

