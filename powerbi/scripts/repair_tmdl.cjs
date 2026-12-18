// Move misplaced table lineage properties ahead of child declarations, without changing expressions.
const fs=require('node:fs'),path=require('node:path');
const dir=path.resolve(__dirname,'../RetailFlow.SemanticModel/definition/tables');
for(const file of fs.readdirSync(dir).filter(f=>f.endsWith('.tmdl'))){
 const p=path.join(dir,file),original=fs.readFileSync(p,'utf8');
 const match=/^\tlineageTag: [^\r\n]+\r?\n/m.exec(original);
 const child=original.search(/^\t(?:measure|column|partition|hierarchy) /m);
 if(match&&child>=0&&match.index>child){
  const without=original.slice(0,match.index)+original.slice(match.index+match[0].length);
  const start=without.indexOf('\n')+1;
  fs.writeFileSync(p,without.slice(0,start)+match[0]+without.slice(start));
  console.log('Repaired table property placement: '+file);
 }
}
