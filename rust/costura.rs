// costura: stitches overlapping raw RGB24 frame segments into one stream.
// Usage: costura <width> <height> <overlap_frames> <total_frames> <segment files...>
// Overlapping frames are cross-faded linearly. Output goes to stdout.
use std::{env,fs::File,io::*};
fn main(){let a:Vec<String>=env::args().collect();let n=|i:usize|a[i].parse::<usize>().unwrap();
let(f,ov,total)=(n(1)*n(2)*3,n(3),n(4));let files=&a[5..];
let mut out=BufWriter::new(stdout().lock());let mut tail:Vec<Vec<u8>>=vec![];let mut done=0;
for(i,p) in files.iter().enumerate(){let len=File::open(p).unwrap().metadata().unwrap().len() as usize/f;
let mut r=BufReader::new(File::open(p).unwrap());let mut next=vec![];
for k in 0..len{let mut b=vec![0u8;f];r.read_exact(&mut b).unwrap();
if i>0&&k<ov{let w=((k+1)*256/(ov+1)) as u32;for(x,y) in b.iter_mut().zip(&tail[k]){*x=((*x as u32*w+*y as u32*(256-w))>>8) as u8;}}
if i+1<files.len()&&k+ov>=len{next.push(b);}else if done<total{out.write_all(&b).unwrap();done+=1;}}
tail=next;}}