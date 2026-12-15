package dev.rallylens;
import java.io.*;
import java.util.zip.GZIPOutputStream;
public class RecorderTest {
    static int sample(Burst b,int start,int end,double accel,double gyro){
        int detected=0;
        for(int t=start;t<end;t+=10){
            if(b.add(true,t*1000000L,0,0,accel))detected++;
            if(b.add(false,t*1000000L,0,gyro,0))detected++;
        }
        return detected;
    }
    public static void main(String[] args)throws Exception{
        Burst b=new Burst();
        assert sample(b,0,500,9.81,0)==0;
        assert sample(b,500,600,25,0)==0;
        assert sample(b,600,900,9.81,9)==0;
        assert sample(b,900,1900,23,8)==1;
        assert sample(b,1900,2100,10,1)==0;
        assert sample(b,2100,2200,24,8)==1;
        assert b.count==2;
        assert !b.add(true,2400000000L,30,0,0);
        assert b.gaps==1;
        assert !b.add(true,2000000000L,20,0,0);
        File f=File.createTempFile("session",".gz");
        try{
            try(GZIPOutputStream out=new GZIPOutputStream(new FileOutputStream(f))){
                out.write("elapsed_ns,sensor,interval_ns,x,y,z,swing_candidate\n# summary,2 swings\n".getBytes());
            }
            assert SessionFile.summary(f).equals("2 swings");
            try(RandomAccessFile io=new RandomAccessFile(f,"rw")){io.setLength(f.length()-7);}
            try{SessionFile.summary(f);throw new AssertionError("Truncated file accepted");}
            catch(IOException expected){}
            assert SessionFile.time(65000).equals("01:05");
        }finally{f.delete();}
        System.out.println("PASS · motion bursts, reset, gaps, session summary and truncation");
    }
}
