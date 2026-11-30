begin;
insert into storage.buckets(id,name,public,file_size_limit)
values ('claimven-inputs','claimven-inputs',false,20000000);
create policy "Upload private detector input" on storage.objects for insert to authenticated
with check (bucket_id='claimven-inputs' and (storage.foldername(name))[1]=(select auth.uid())::text);
create policy "Read private detector input" on storage.objects for select to authenticated
using (bucket_id='claimven-inputs' and (storage.foldername(name))[1]=(select auth.uid())::text);
create policy "Remove private detector input" on storage.objects for delete to authenticated
using (bucket_id='claimven-inputs' and (storage.foldername(name))[1]=(select auth.uid())::text);
create index veritas_reports_by_mode on public.veritas_reports(user_id,mode,created_at desc);
commit;
