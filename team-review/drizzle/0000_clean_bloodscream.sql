CREATE TABLE `jobs` (
	`video` text PRIMARY KEY NOT NULL,
	`owner` text NOT NULL,
	`active` text,
	`state` text NOT NULL,
	`stamp` integer NOT NULL
);
--> statement-breakpoint
CREATE UNIQUE INDEX `jobs_active_unique` ON `jobs` (`active`);--> statement-breakpoint
CREATE TABLE `labels` (
	`id` text PRIMARY KEY NOT NULL,
	`video` text NOT NULL,
	`ms` integer NOT NULL,
	`shot` text NOT NULL,
	`player` text NOT NULL,
	`hand` text NOT NULL,
	`view` text NOT NULL,
	`saved` integer NOT NULL
);
--> statement-breakpoint
CREATE UNIQUE INDEX `one_contact` ON `labels` (`video`,`ms`,`player`);