package dev.rallylens;

import java.util.*;
import java.io.*;
import java.util.zip.GZIPInputStream;
import java.text.SimpleDateFormat;

final class SessionFile {
    static final String PATH="/rally/v1/", SUFFIX=".csv.gz";
    static final long MAX=64L*1024*1024;
    static String name(long id){return id+SUFFIX;}
    static File[] list(File root){
        File[] files=root.listFiles(f->f.getName().matches("[0-9]{13}\\.csv\\.gz"));
        if(files==null)return new File[0];
        Arrays.sort(files,Collections.reverseOrder());
        return files;
    }
    static String time(long ms){
        return String.format(Locale.US,"%02d:%02d",ms/60000,ms/1000%60);
    }
    static String date(File file){
        long id=Long.parseLong(file.getName().substring(0,13));
        return new SimpleDateFormat("d MMM · HH:mm",Locale.getDefault()).format(new Date(id));
    }
    static String summary(File file)throws IOException{
        String last="";
        long budget=256L*1024*1024;
        try(BufferedReader in=new BufferedReader(new InputStreamReader(new GZIPInputStream(new FileInputStream(file)),"UTF-8"))){
            for(String s;(s=in.readLine())!=null;){
                budget-=s.length()+1;
                if(budget<0||s.length()>1024)throw new IOException("Invalid size");
                last=s;
            }
        }
        if(!last.startsWith("# summary,"))throw new IOException("Incomplete recording");
        return last.substring(10);
    }
}
