-- usage: sqlite3 -header G0-c6.sqlite < mx_project_grids.sql > G0-c6.mx_project-grids.txt
-- All mx_project launch shapes (both GPUs, all phases) with launches per step (77 steps in G0-c6).
-- grid.y alone is ambiguous (1-8 rows one tile vs 32 rows four tiles; 9-16 vs 33-64);
-- owner_shapes.py --mx resolves it with the range's row count.
select gridX, gridY, gridZ, count(*)/77.0 as per_step, round(avg(end-start)/1000.0,1) as mean_us,
       round(min(end-start)/1000.0,1) as min_us
from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName
where s.value = 'mx_project' group by gridX, gridY, gridZ having per_step > 0.5 order by gridX, gridZ, gridY;
