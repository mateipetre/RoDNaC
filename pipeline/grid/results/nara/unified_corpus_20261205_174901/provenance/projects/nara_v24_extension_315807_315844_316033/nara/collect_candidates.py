"""Optional convenience: retrieve ClaimReview metadata from user-provided public fact-check URLs.
Never assigns mapped gold verdicts or chooses supporting evidence automatically.
"""
import argparse,csv,json,time,re
from html.parser import HTMLParser
from urllib.parse import urlsplit
import requests
class Parser(HTMLParser):
    def __init__(self):super().__init__();self.in_json=False;self.buf=[];self.docs=[];self.links=[]
    def handle_starttag(self,t,attrs):
        a=dict(attrs)
        if t=='script' and a.get('type')=='application/ld+json':self.in_json=True;self.buf=[]
        if t=='a' and a.get('href','').startswith('http'):self.links.append(a['href'])
    def handle_data(self,d):
        if self.in_json:self.buf.append(d)
    def handle_endtag(self,t):
        if t=='script' and self.in_json:
            self.in_json=False
            try:self.docs.append(json.loads(''.join(self.buf)))
            except ValueError:pass

def reviews(x):
    if isinstance(x,dict):
        if 'ClaimReview' in str(x.get('@type','')):yield x
        for v in x.values():yield from reviews(v)
    elif isinstance(x,list):
        for v in x:yield from reviews(v)
def main():
    p=argparse.ArgumentParser();p.add_argument('--urls',required=True);p.add_argument('--out',required=True);a=p.parse_args();fields=['id','claim_ro','evidence_text','evidence_url','factcheck_url','verdict','source','reviewed_by','original_urls','original_verdict','candidate_links','retrieval_status'];s=requests.Session();s.headers['User-Agent']='RoDNaC-research/2.1 (metadata retrieval; curated evidence required)'
    with open(a.out,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i,u in enumerate(dict.fromkeys(x.strip() for x in open(a.urls,encoding='utf-8') if x.strip())):
            row={'id':f'FC{i+1:04d}','factcheck_url':u,'source':urlsplit(u).netloc}
            try:
                r=s.get(u,timeout=25);r.raise_for_status();parser=Parser();parser.feed(r.text); rr=next((x for d in parser.docs for x in reviews(d)),None)
                if rr:row.update(claim_ro=rr.get('claimReviewed',''),original_verdict=rr.get('reviewRating',{}).get('alternateName',''),retrieval_status='claimreview_found')
                else:row['retrieval_status']='manual_review_required'
                row['candidate_links']='|'.join(dict.fromkeys(parser.links))
            except Exception as e:row['retrieval_status']=str(e)
            w.writerow(row);f.flush();time.sleep(1.0)
if __name__=='__main__':main()
