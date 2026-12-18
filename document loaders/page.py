from langchain_community.document_loaders import WebBaseLoader

url = "https://www.apple.com/in/shop/buy-mac/macbook-pro-proled-xdr/14-inch-space-black-standard-display-apple-m5-pro-chip-15-core-cpu-16-core-gpu-24gb-memory-1tb-storage?afid=p240%7Cgo~cmp-11189655279~adg-201106221346~ad-829915878176_pla-2507761323583~dev-c~ext-~prd-MJ2K4HN%2FA-IN~mca-5055540~nt-search&cid=aos-in-kwgo-pla-mac-mac--product-MJ2K4HN%2FA-IN"

data = WebBaseLoader(url)

docs = data.load()
print((docs[0].page_content))