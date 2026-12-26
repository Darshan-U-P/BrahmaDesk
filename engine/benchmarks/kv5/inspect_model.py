from pathlib import Path
import struct,collections,json,sys
p=Path(sys.argv[1])
f=p.open("rb")
def read(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def string():return f.read(read('Q')).decode()
def val(t):
 if t==8:return string()
 if t==9:
  typ=read('I')
  for _ in range(read('Q')):val(typ)
  return
 return read({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t])
assert f.read(4)==b'GGUF' and read('I')==3
count,n=read('Q'),read('Q')
meta={}
for _ in range(n):
 k=string();v=val(read('I'))
 if not k.startswith('tokenizer'):meta[k]=v
names=[]
for _ in range(count):
 names.append(string())
 f.seek(8*read('I')+12,1)
print(json.dumps(dict(file=p.name,size=p.stat().st_size,metadata=meta,tensors=count,types=collections.Counter(x.split('.',2)[-1] if x.startswith('blk.') else x for x in names)),indent=2))
