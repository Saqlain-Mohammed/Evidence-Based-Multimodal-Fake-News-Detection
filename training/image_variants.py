from io import BytesIO
from PIL import Image, ImageOps

def transform(raw, mode):
    if mode == 'native':
        return raw
    with Image.open(BytesIO(raw)) as src:
        image = ImageOps.exif_transpose(src).convert('RGB')
    if mode in ('tiny','enlarged'):
        size = tuple(round(n*32/min(image.size)) for n in image.size)
        image = image.resize(size,Image.Resampling.LANCZOS)
        if mode=='enlarged':
            image = image.resize(tuple(n*12 for n in size),Image.Resampling.BICUBIC)
    elif mode=='screen':
        thumb = ImageOps.contain(image,(480,480))
        image = Image.new('RGB',(512,512),(24,28,36))
        image.paste(thumb,((512-thumb.width)//2,(512-thumb.height)//2))
    elif mode!='jpeg':
        raise ValueError('Unknown variant')
    buf = BytesIO()
    image.save(buf,'JPEG' if mode=='jpeg' else 'PNG',quality=75)
    return buf.getvalue()
