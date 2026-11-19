import json,os,sys
def guard(event,args):
 if event in ('socket.connect','socket.connect_ex','socket.getaddrinfo','socket.bind'):raise RuntimeError('CPU terminal finalizer forbids network operations')
sys.addaudithook(guard)
directory=os.environ['K3_CPU_NETWORK_GUARD_RECEIPT'];pid=os.getpid()
path=os.path.join(directory,str(pid)+'.json');temporary=path+'.pending'
with open(temporary,'x',encoding='utf8') as s:json.dump({'pid':pid,'parent_pid':os.getppid(),'stage_nonce':os.environ['K3_CPU_STAGE_NONCE'],'network_disabled':True},s)
os.link(temporary,path);os.unlink(temporary)
