import {sqliteTable,text,integer,uniqueIndex} from "drizzle-orm/sqlite-core";
export const jobs=sqliteTable("jobs",{
 video:text("video").primaryKey(),owner:text("owner").notNull(),active:text("active").unique(),
 state:text("state").notNull(),stamp:integer("stamp").notNull()
});
export const labels=sqliteTable("labels",{
 id:text("id").primaryKey(),video:text("video").notNull(),ms:integer("ms").notNull(),
 shot:text("shot").notNull(),player:text("player").notNull(),hand:text("hand").notNull(),view:text("view").notNull(),
 saved:integer("saved").notNull()
}, t=>[uniqueIndex("one_contact").on(t.video,t.ms,t.player)]);
