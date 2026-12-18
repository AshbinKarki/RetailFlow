// Targeted, idempotent refinements; never rebuild page geometry or theme.
const fs=require('node:fs'),path=require('node:path');
const root=path.resolve(__dirname,'..'),model=path.join(root,'RetailFlow.SemanticModel/definition/tables/dim_products.tmdl');
let t=fs.readFileSync(model,'utf8');
if(!t.includes('\tcolumn product_display_label')){
 const at=t.indexOf('\tpartition dim_products = m');if(at<0)throw Error('Product partition not found');
 t=t.slice(0,at)+'\tcolumn product_display_label\n\t\tdataType: string\n\t\tsummarizeBy: none\n\t\tsourceColumn: product_display_label\n\n'+t.slice(at);
 const end=/in\r?\n\t{4}    #"Changed Type"/;
 if(!end.test(t))throw Error('Unexpected product query ending');
 t=t.replace(end,`in
				    let
				        Products = Table.Buffer(#"Changed Type"),
				        // Group before VertiPaq encoding; exact hexadecimal keys retain original case.
				        Variants = Table.Buffer(Table.Group(Products, {"stock_code"}, {{"Keys", each List.Sort([product_key], Comparer.Ordinal), type list}}, GroupKind.Global, Comparer.OrdinalIgnoreCase)),
				        Labeled = Table.AddColumn(Products, "product_display_label", each
				            let
				                Code = [stock_code], Key = [product_key],
				                Keys = Table.SelectRows(Variants, (v) => Comparer.OrdinalIgnoreCase(v[stock_code], Code) = 0){0}[Keys],
				                Variant = if List.Count(Keys) > 1 then " [case variant " & Text.From(List.PositionOf(Keys, Key, Occurrence.First, Comparer.Ordinal) + 1, "en-US") & "]" else "",
				                Description = if [product_description] = null or Text.Trim([product_description]) = "" then "No description" else Text.Trim([product_description])
				            in Code & Variant & " — " & Description, type text),
				        Checked = if Table.RowCount(Labeled) <> Table.RowCount(Products) or List.Count(List.Distinct(Labeled[product_display_label], Comparer.OrdinalIgnoreCase)) <> Table.RowCount(Products) then error "Product display labels must preserve every row and be unique ignoring case." else Labeled
				    in Checked`);
 fs.writeFileSync(model,t);
}
const read=p=>JSON.parse(fs.readFileSync(p,'utf8')),lit=v=>({expr:{Literal:{Value:typeof v==='string'?"'"+v.replaceAll("'","''")+"'":typeof v==='boolean'?String(v):v+'D'}}});
const pages=path.join(root,'RetailFlow.Report/definition/pages');
function rebind(o){if(!o||typeof o!=='object')return;for(const [k,v] of Object.entries(o)){if(k==='Property'&&v==='product_key')o[k]='product_display_label';else if((k==='queryRef')&&v==='dim_products.product_key')o[k]='dim_products.product_display_label';else if((k==='nativeQueryRef'||k==='displayName')&&v==='Product key')o[k]='Product';else rebind(v);}}
let count=0;
for(const id of fs.readdirSync(pages)){const pp=path.join(pages,id,'page.json');if(!fs.existsSync(pp))continue;const pg=read(pp);for(const vid of fs.readdirSync(path.join(pages,id,'visuals'))){const p=path.join(pages,id,'visuals',vid,'visual.json');if(!fs.existsSync(p))continue;const a=read(p),v=a.visual;
 if(pg.displayName==='Product Performance'){
  rebind(v.query);rebind(a.filterConfig);
  const title=v.visualContainerObjects?.title?.[0]?.properties?.text?.expr?.Literal;
  if(title?.Value==="'Product (case-safe key)'")title.Value="'Product'";
  const sub=v.visualContainerObjects?.subTitle?.[0]?.properties?.text?.expr?.Literal;
  if(sub?.Value==="'Case-safe keys; descriptions in detail'")sub.Value="'Stock code and description • case variants identified'";
 }
 const n=v.query?.queryState?.Data?.projections?.[0]?.field?.Measure?.Property;
 if(['Average Order Value','Cancellation Value Rate'].includes(n)){
  for(const e of v.objects.value){e.properties.labelPrecision=lit(2);e.properties.labelDisplayUnits=lit(1);e.properties.customFormatString=lit(n==='Average Order Value'?'£#,##0.00':'0.00%');}
  if(n==='Cancellation Value Rate')for(const e of v.objects.label){e.properties.text=lit('Cancellation Value Rate');e.properties.fontSize=lit(11);}
 }
 if(v.visualType==='lineChart'){v.objects.lineStyles=[{properties:{lineChartType:lit('linear'),strokeWidth:lit(3),areaShow:lit(false)}}];}
 if(v.visualType==='clusteredBarChart'&&v.query?.queryState?.Category?.projections?.[0]?.field?.Column?.Property==='country')v.objects.labels=[{properties:{show:lit(true),labelDisplayUnits:lit(1),labelPrecision:lit(2),valueCustomFormatString:lit('£#,##0.00'),fontSize:lit(10)}}];
 fs.writeFileSync(p,JSON.stringify(a,null,2)+'\n');count++;
}}
console.log('Refined '+count+' visuals; geometry and theme preserved. Product labels require dimension refresh.');
