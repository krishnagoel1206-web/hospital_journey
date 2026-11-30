package bda.localfs;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.net.URI;

import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.LocalFileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.fs.RawLocalFileSystem;
import org.apache.hadoop.fs.permission.FsPermission;

/**
 * Local file system for running Spark on Windows WITHOUT winutils.exe / hadoop.dll.
 *
 * Hadoop's RawLocalFileSystem shells out to winutils.exe on Windows to read and set POSIX
 * permissions and owners. Local Spark jobs do not need either, so this class:
 *   - makes setPermission / setOwner no-ops, and
 *   - builds FileStatus objects from java.io.File (size, type, modification time) with a
 *     default permission instead of asking winutils.
 * Everything else (create, open, rename, delete, mkdirs) is plain RawLocalFileSystem.
 * Enabled with spark.hadoop.fs.file.impl=bda.localfs.NoWinutilsLocalFileSystem.
 */
public class NoWinutilsLocalFileSystem extends LocalFileSystem {

    public NoWinutilsLocalFileSystem() {
        super(new Raw());
    }

    public static class Raw extends RawLocalFileSystem {
        private static final FsPermission DIR_PERM = new FsPermission((short) 0755);
        private static final FsPermission FILE_PERM = new FsPermission((short) 0644);

        @Override
        public void setPermission(Path p, FsPermission permission) {
            // no-op: permissions are not meaningful for local Spark output on Windows
        }

        @Override
        public void setOwner(Path p, String username, String groupname) {
            // no-op
        }

        private FileStatus statusOf(File file, Path path) {
            boolean dir = file.isDirectory();
            long len = dir ? 0L : file.length();
            Path qualified = path.makeQualified(getUri(), getWorkingDirectory());
            return new FileStatus(len, dir, 1, getDefaultBlockSize(qualified), file.lastModified(),
                    file.lastModified(), dir ? DIR_PERM : FILE_PERM, "", "", qualified);
        }

        @Override
        public FileStatus getFileStatus(Path f) throws IOException {
            File file = pathToFile(f);
            if (!file.exists()) {
                throw new FileNotFoundException("File " + f + " does not exist");
            }
            return statusOf(file, f);
        }

        @Override
        public FileStatus getFileLinkStatus(Path f) throws IOException {
            return getFileStatus(f);
        }

        @Override
        public FileStatus[] listStatus(Path f) throws IOException {
            File file = pathToFile(f);
            if (!file.exists()) {
                throw new FileNotFoundException("File " + f + " does not exist");
            }
            if (!file.isDirectory()) {
                return new FileStatus[] {statusOf(file, f)};
            }
            String[] names = file.list();
            if (names == null) {
                throw new IOException("Cannot list " + f);
            }
            FileStatus[] out = new FileStatus[names.length];
            for (int i = 0; i < names.length; i++) {
                Path child = new Path(f, names[i]);
                out[i] = statusOf(new File(file, names[i]), child);
            }
            return out;
        }
    }

    // keep the URI scheme 'file'
    @Override
    public URI getUri() {
        return super.getUri();
    }
}
