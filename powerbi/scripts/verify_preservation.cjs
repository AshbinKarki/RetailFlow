const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const root=path.resolve(__dirname,'..'),backup=process.argv[2];if(!backup)throw Error('Supply external backup directory');
const digest=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
for(const rel of ['RetailFlow.pbix','RetailFlow.SemanticModel/definition/relationships.tmdl','RetailFlow.SemanticModel/definition/model.tmdl'])if(digest(path.join(root,rel))!==digest(path.join(backup,rel)))throw Error('Preservation mismatch '+rel);
const dir='RetailFlow.SemanticModel/definition/tables';let checks=0;
for(const f of fs.readdirSync(path.join(backup,dir))){const old=fs.readFileSync(path.join(backup,dir,f),'utf8'),now=fs.readFileSync(path.join(root,dir,f),'utf8');
 // Remove only added measures identified by their generator-owned display folder.
 const stripped=now.replace(/^\tmeasure '[^']+' = [^\r\n]*\r?\n\t\tformatString: [^\r\n]*\r?\n\t\tdisplayFolder: RetailFlow Analytics\r?\n/gm,'');
 const normalize=s=>s.split(/\r?\n/).filter(line=>line.trim()!=='').join('\n');
 if(normalize(stripped)!==normalize(old))throw Error('Existing table definition changed '+f);checks++;
}
console.log(`Preserved PBIX, relationships, model metadata and all existing content in ${checks} TMDL tables.`);
