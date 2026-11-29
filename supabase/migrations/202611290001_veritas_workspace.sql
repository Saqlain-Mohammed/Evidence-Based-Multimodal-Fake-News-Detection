begin;

create table public.veritas_profiles (
    user_id uuid primary key references auth.users(id) on delete cascade default auth.uid(),
    display_name text not null default '' check (char_length(display_name) <= 80),
    theme text not null default 'dark' check (theme in ('dark', 'light', 'system')),
    complete_notice boolean not null default false,
    save_history boolean not null default true,
    live_evidence boolean not null default false
);

create table public.veritas_reports (
    id text primary key check (id ~ '^[0-9a-f]{32}$'),
    user_id uuid not null references auth.users(id) on delete cascade default auth.uid(),
    created_at timestamptz not null default now(),
    mode text not null check (mode in ('news', 'all', 'text', 'image', 'video', 'audio')),
    title text not null check (char_length(title) <= 300),
    result jsonb not null check (jsonb_typeof(result) = 'object' and octet_length(result::text) <= 5000000)
);

create index veritas_reports_by_owner on public.veritas_reports (user_id, created_at desc);
alter table public.veritas_profiles enable row level security;
alter table public.veritas_reports enable row level security;

revoke all on public.veritas_profiles, public.veritas_reports from anon, authenticated;
grant select, insert, update on public.veritas_profiles to authenticated;
grant select, insert, delete on public.veritas_reports to authenticated;

create policy "Owners read profiles" on public.veritas_profiles for select to authenticated
    using ((select auth.uid()) = user_id);
create policy "Owners create profiles" on public.veritas_profiles for insert to authenticated
    with check ((select auth.uid()) = user_id);
create policy "Owners update profiles" on public.veritas_profiles for update to authenticated
    using ((select auth.uid()) = user_id) with check ((select auth.uid()) = user_id);
create policy "Owners read reports" on public.veritas_reports for select to authenticated
    using ((select auth.uid()) = user_id);
create policy "Owners create reports" on public.veritas_reports for insert to authenticated
    with check ((select auth.uid()) = user_id);
create policy "Owners delete reports" on public.veritas_reports for delete to authenticated
    using ((select auth.uid()) = user_id);

commit;
