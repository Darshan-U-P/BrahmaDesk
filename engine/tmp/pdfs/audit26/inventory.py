from scan import *
import tree_sitter as ts,tree_sitter_cpp as cpp
from collections import defaultdict
import ast
inv=json.loads((work/'snapshot.json').read_text())
parser=ts.Parser(ts.Language(cpp.language()))
def read(p):return Path(p).read_text(encoding='utf-8-sig',errors='replace')
def symbols(path):
 data=Path(path).read_bytes()
 root=parser.parse(data).root_node
 found=[]
 def walk(n):
    if n.type in ('class_specifier','struct_specifier','enum_specifier'):
        k=n.child_by_field_name('name')
        if k:found.append((k.start_point.row+1,k.text.decode()))
    if n.type in ('function_definition','declaration','field_declaration'):
        dec=n.child_by_field_name('declarator')
        if dec and dec.type=='pointer_declarator':dec=dec.child_by_field_name('declarator')
        if dec and dec.type=='function_declarator':
            k=dec.child_by_field_name('declarator')
            if k:found.append((k.start_point.row+1,k.text.decode()+'()'))
        if n.type=='function_definition':return
    for c in n.named_children:walk(c)
 walk(root)
 for ln,line in enumerate(data.decode('utf8',errors='replace').splitlines(),1):
    match=re.match(r'^\s*(?:class|struct|enum class)\s+(\w+)\s*(?:final\s*)?[:{]',line)
    if match:found.append((ln,match.group(1)))
 return sorted(set(found))
roles=dict(line.split('|',1) for line in (work/'roles.txt').read_text().splitlines() if '|' in line)
def tab(head,rows):
 return '\n'.join(['| '+' | '.join(head)+' |','|'+'---|'*len(head)]+['| '+' | '.join(str(x).replace('|','/').replace('\n',' ') for x in r)+' |' for r in rows])+'\n\n'
def save(n,s): (out/('BhramaEngine_'+n+'.md')).write_text(s,encoding='utf8')
def src(p):return Path(p).suffix in {'.cpp','.hpp','.cu','.cuh','.h'}
prod=[p for p in inv if src(p) and not p.startswith('tests/')]
prod.sort(key=lambda p:(p.count('/'),p))
parts=[]
for p in prod:
 sy=symbols(p)
 role=roles.get(Path(p).stem,'')
 if not role: print('missing',p)
 body='### '+p+'\n\n'+role+'  \n'+str(inv[p]['lines'])+' lines. '
 deps=re.findall(r'#include\s+"([^"]+)"',read(p))
 if deps:body+='Local includes: '+', '.join(deps)+'. '
 body+='\n\n'
 for i in range(0,len(sy),10):
    body+=' · '.join(str(k)+' '+v for k,v in sy[i:i+10])+'\n\n'
 parts.append(body)
a='# BhramaEngine source inventory\n\nWorking tree based on 51f2bf5, including local changes. Paths are relative to the engine directory. Symbols carry 1-based line numbers. This is a syntax index, not a public ABI. Conditional compilation, macros and CUDA extensions can affect extraction. Header and implementation pairs share a responsibility description.\n\n## 1  Production code\n\n'+''.join(parts)
cm=read('CMakeLists.txt')
targets=[]
for i,t in enumerate(cm.splitlines(),1):
 m=re.search(r'add_(executable|library|test)\((?:NAME )?(\S+?)(?:\s|\))',t)
 if m:targets.append((i,*m.groups()))
a+='## 2  CMake declarations\n\n'+tab(['Line','Kind','Name'],targets)
a+='## 3  CLI and environment index\n\n'
for p in ('BhramaEngine.cpp','core/native/cli.hpp'):
 opts=defaultdict(list)
 for i,t in enumerate(read(p).splitlines(),1):
    for key in re.findall(r'"((?:--?[\w-]+|BHRAMA_[A-Z_]+))"',t):opts[key].append(i)
 a+='### '+p+'\n\n'+tab(['Option or variable','Source lines'],[(k,', '.join(map(str,v))) for k,v in opts.items()])
a+='## 4  Test and benchmark drivers\n\n'
for p in inv:
 if p.endswith(('.py','.ps1','.cpp')) and p not in prod:
    s=read(p)
    funcs=re.findall(r'^(?:async )?def (\w+)|^function\s+([\w-]+)',s,re.M|re.I)
    tags=[x or y for x,y in funcs]
    if p.endswith('.cpp'):tags=[f'{i} {v}' for i,v in symbols(p)]
    a+='### '+p+'\n\n'+roles.get(Path(p).stem,'')+'  \n'
    a+=' · '.join(tags[:30])+'\n\n' if tags else str(inv[p]['lines'])+' lines. See the input checks and top-level entry point.\n\n'
a+='## 5  Archive map\n\n'
groups=defaultdict(list)
for p in inv:
 if p.startswith('benchmarks/'):groups['/'.join(p.split('/')[:2]) if p.count('/')>1 else 'benchmarks'].append(p)
a+=tab(['Directory','Files','Contents'],[(k,len(v),', '.join(str(n)+' '+e for e,n in Counter(Path(p).suffix or Path(p).name for p in v).items())) for k,v in sorted(groups.items())])
a+='### Reports and reference records\n\n'+tab(['Path','Lines'],[(p,d.get('lines','')) for p,d in inv.items() if p.endswith('.md') or p.startswith('docs/') and not p.endswith('.md')])
(work/'appendix.md').write_text(a,encoding='utf8')
a+='## 6  Full file ledger\n\nThe ledger covers authored files and evidence including raw run outputs. Compiled trees, caches, temporary tooling, Git internals and model files are excluded. SSE markers count literal data fields. BIN files are fingerprinted as opaque data.\n\n'
def desc(d):
 if 'schema'in d:return str(d.get('items',''))+' items, '+d['schema']
 if 'events'in d:return str(d['events'])+' events, DONE '+str(d['complete'])
 return str(d.get('lines','binary'))+(' lines' if 'lines'in d else '')
a+=tab(['Path','Bytes','Shape','SHA-256'],[(p,d['size'],desc(d),d['sha']) for p,d in sorted(inv.items())])
save('Source_Inventory',a)
print(len(prod),len(a),len(targets))

